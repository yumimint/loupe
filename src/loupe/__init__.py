import collections
import ctypes
import os
import sys
import threading
import time
import tkinter as tk
from tkinter import messagebox, simpledialog

import cv2
import glfw
import numpy as np
import pyperclipimg
from cv2_enumerate_cameras import CameraInfo, enumerate_cameras
from OpenGL.GL import *
from OpenGL.GL import shaders
from PIL import Image, ImageDraw, ImageFont


class LatestFrameBuffer:
    """スレッドセーフに最新フレームと連番IDを保持するバッファ。"""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._frame: np.ndarray | None = None
        self._frame_id: int = 0

    def push(self, frame: np.ndarray) -> None:
        with self._lock:
            self._frame = frame
            self._frame_id += 1

    def get_if_updated(self, last_id: int) -> tuple[np.ndarray | None, int]:
        with self._lock:
            if self._frame is None or self._frame_id == last_id:
                return None, last_id
            return self._frame, self._frame_id


def camera_worker(
    cap: cv2.VideoCapture,
    expected_shape: tuple[int, int],
    buffer: LatestFrameBuffer,
    stop_event: threading.Event,
    disconnect_event: threading.Event,
) -> None:
    """別スレッドで継続的にcap.read()を実行し、最新フレームを格納する。

    読み取り失敗が続いたらカメラ切断とみなし、disconnect_eventを
    セットして終了する（一時的な失敗では切断扱いにしない）。
    """
    failures = 0
    while not stop_event.is_set():
        ret, frame = cap.read()
        if (
            not ret
            or frame is None
            or frame.size == 0
            or frame.shape[:2] != expected_shape
        ):
            failures += 1
            if failures >= 30:
                disconnect_event.set()
                return
            # 切断時に高速ループでCPUを回し続けないようにする。
            stop_event.wait(0.1)
            continue
        failures = 0
        buffer.push(frame)


def compute_aspect_viewport(
    fb_w: int, fb_h: int, img_w: int, img_h: int
) -> tuple[int, int, int, int]:
    """アスペクト比を維持したまま中央配置するビューポート (x, y, w, h) を返す。"""
    if fb_w <= 0 or fb_h <= 0 or img_w <= 0 or img_h <= 0:
        return 0, 0, max(fb_w, 0), max(fb_h, 0)

    win_aspect = fb_w / fb_h
    img_aspect = img_w / img_h

    if win_aspect > img_aspect:
        vp_h = fb_h
        vp_w = max(1, round(vp_h * img_aspect))
        vp_x = (fb_w - vp_w) // 2
        vp_y = 0
    else:
        vp_w = fb_w
        vp_h = max(1, round(vp_w / img_aspect))
        vp_x = 0
        vp_y = (fb_h - vp_h) // 2

    return vp_x, vp_y, vp_w, vp_h


class FastCoreTextureUploader:
    """(H, W, 3) uint8 BGR配列をダブルバッファPBOでテクスチャへ転送する。"""

    def __init__(self, width: int, height: int) -> None:
        self.width = width
        self.height = height
        self.byte_size = width * height * 3
        self.index = 0

        self.tex_id = glGenTextures(1)
        glBindTexture(GL_TEXTURE_2D, self.tex_id)
        glPixelStorei(GL_UNPACK_ALIGNMENT, 1)
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR)
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR)
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE)
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE)
        glTexImage2D(
            GL_TEXTURE_2D,
            0,
            GL_RGB8,
            width,
            height,
            0,
            GL_RGB,
            GL_UNSIGNED_BYTE,
            None,
        )
        glBindTexture(GL_TEXTURE_2D, 0)

        self.pbo_ids = glGenBuffers(2)
        for pbo_id in self.pbo_ids:
            glBindBuffer(GL_PIXEL_UNPACK_BUFFER, pbo_id)
            glBufferData(GL_PIXEL_UNPACK_BUFFER, self.byte_size, None, GL_STREAM_DRAW)
        glBindBuffer(GL_PIXEL_UNPACK_BUFFER, 0)

    def update(self, img_bgr: np.ndarray) -> None:
        """毎フレーム呼ばれる更新処理。(H, W, 3) uint8 BGR配列をそのまま転送する。"""
        if img_bgr.dtype != np.uint8:
            raise ValueError(f"uint8配列を指定してください（現在: {img_bgr.dtype}）")
        if img_bgr.shape != (self.height, self.width, 3):
            raise ValueError(
                f"({self.height}, {self.width}, 3) を指定してください（現在:"
                f" {img_bgr.shape}）"
            )

        # すでにC連続配列ならコピーせずそのままポインタを参照
        img_contig = (
            img_bgr if img_bgr.flags["C_CONTIGUOUS"] else np.ascontiguousarray(img_bgr)
        )

        curr_pbo = self.pbo_ids[self.index]
        self.index ^= 1
        next_pbo = self.pbo_ids[self.index]

        glBindTexture(GL_TEXTURE_2D, self.tex_id)
        glPixelStorei(GL_UNPACK_ALIGNMENT, 1)

        glBindBuffer(GL_PIXEL_UNPACK_BUFFER, curr_pbo)
        glTexSubImage2D(
            GL_TEXTURE_2D,
            0,
            0,
            0,
            self.width,
            self.height,
            GL_RGB,
            GL_UNSIGNED_BYTE,
            ctypes.c_void_p(0),
        )

        glBindBuffer(GL_PIXEL_UNPACK_BUFFER, next_pbo)
        glBufferData(GL_PIXEL_UNPACK_BUFFER, self.byte_size, None, GL_STREAM_DRAW)
        ptr = glMapBuffer(GL_PIXEL_UNPACK_BUFFER, GL_WRITE_ONLY)
        if ptr:
            ctypes.memmove(ptr, img_contig.ctypes.data, self.byte_size)
            glUnmapBuffer(GL_PIXEL_UNPACK_BUFFER)

        glBindBuffer(GL_PIXEL_UNPACK_BUFFER, 0)
        glBindTexture(GL_TEXTURE_2D, 0)

    def release(self) -> None:
        glDeleteBuffers(2, self.pbo_ids)
        glDeleteTextures([self.tex_id])


class FullscreenQuad:
    """画面全体を覆う2三角形（クアッド）のVAO/VBOを管理する。"""

    def __init__(self) -> None:
        vs = shaders.compileShader(self.VERTEX_SHADER, GL_VERTEX_SHADER)
        fs = shaders.compileShader(self.FRAGMENT_SHADER, GL_FRAGMENT_SHADER)
        self.program = shaders.compileProgram(vs, fs)
        self.mirror_loc = glGetUniformLocation(self.program, "uMirror")
        self.zoom_loc = glGetUniformLocation(self.program, "uZoom")
        self.contrast_loc = glGetUniformLocation(self.program, "uContrast")
        glDeleteShader(vs)
        glDeleteShader(fs)

        vertices = np.array(
            [
                -1.0,
                -1.0,
                0.0,
                0.0,
                1.0,
                -1.0,
                1.0,
                0.0,
                1.0,
                1.0,
                1.0,
                1.0,
                -1.0,
                -1.0,
                0.0,
                0.0,
                1.0,
                1.0,
                1.0,
                1.0,
                -1.0,
                1.0,
                0.0,
                1.0,
            ],
            dtype=np.float32,
        )

        self.vao = glGenVertexArrays(1)
        self.vbo = glGenBuffers(1)

        glBindVertexArray(self.vao)
        glBindBuffer(GL_ARRAY_BUFFER, self.vbo)
        glBufferData(GL_ARRAY_BUFFER, vertices.nbytes, vertices, GL_STATIC_DRAW)

        stride = 4 * vertices.itemsize
        glEnableVertexAttribArray(0)
        glVertexAttribPointer(0, 2, GL_FLOAT, GL_FALSE, stride, ctypes.c_void_p(0))

        glEnableVertexAttribArray(1)
        glVertexAttribPointer(
            1,
            2,
            GL_FLOAT,
            GL_FALSE,
            stride,
            ctypes.c_void_p(2 * vertices.itemsize),
        )

        glBindBuffer(GL_ARRAY_BUFFER, 0)
        glBindVertexArray(0)

    def draw(
        self,
        tex_id: int,
        mirror_enabled: bool,
        zoom: float = 1.0,
        contrast: float = 1.0,
    ) -> None:
        glUseProgram(self.program)
        glUniform1i(self.mirror_loc, 1 if mirror_enabled else 0)
        glUniform1f(self.zoom_loc, zoom)
        glUniform1f(self.contrast_loc, contrast)
        glActiveTexture(GL_TEXTURE0)
        glBindTexture(GL_TEXTURE_2D, tex_id)
        glBindVertexArray(self.vao)
        glDrawArrays(GL_TRIANGLES, 0, 6)
        glBindVertexArray(0)
        glBindTexture(GL_TEXTURE_2D, 0)
        glUseProgram(0)

    def release(self) -> None:
        glDeleteBuffers(1, [self.vbo])
        glDeleteVertexArrays(1, [self.vao])
        glDeleteProgram(self.program)

    VERTEX_SHADER = """\
#version 330 core
layout (location = 0) in vec2 aPos;
layout (location = 1) in vec2 aTexCoord;

out vec2 vTexCoord;

void main() {
    gl_Position = vec4(aPos, 0.0, 1.0);
    vTexCoord = aTexCoord;
}
"""

    FRAGMENT_SHADER = """\
#version 330 core
in vec2 vTexCoord;
out vec4 FragColor;

uniform sampler2D uTexture;
uniform bool uMirror;
uniform float uZoom;
uniform float uContrast;

void main() {
    // 中心を基準にズームする（uZoom=2.0で中央50%領域を拡大）。
    vec2 coord = 0.5 + (vTexCoord - 0.5) / uZoom;
    float u = uMirror ? (1.0 - coord.x) : coord.x;
    // NumPy配列（左上原点）に合わせてY軸を反転してサンプリング
    float v = 1.0 - coord.y;
    // OpenCVのBGR順データをフラグメントシェーダでRGB順へ変換
    vec3 rgb = texture(uTexture, vec2(u, v)).rgb.bgr;
    // 0.5を基準にコントラストを調整する（uContrast=1.0で無効）。
    rgb = clamp((rgb - 0.5) * uContrast + 0.5, 0.0, 1.0);
    FragColor = vec4(rgb, 1.0);
}
"""


def list_cameras() -> list[CameraInfo]:
    """接続されているカメラを列挙する。

    全バックエンドを調べると同じカメラが重複するため、
    プラットフォームごとの標準バックエンドで列挙し、
    見つからなければ全バックエンドから重複を除いて返す。
    """
    preferred = {
        "win32": cv2.CAP_MSMF,
        "darwin": cv2.CAP_AVFOUNDATION,
    }.get(sys.platform, cv2.CAP_V4L2)
    try:
        cameras = enumerate_cameras(preferred)
    except Exception:  # noqa: BLE001
        cameras = []
    if cameras:
        return cameras

    seen = set()
    unique = []
    for camera in enumerate_cameras():
        key = (camera.vid, camera.pid, camera.name)
        if key not in seen:
            seen.add(key)
            unique.append(camera)
    return unique


def choose_camera_and_monitor(
    cameras: list[CameraInfo],
    monitor_labels: list[str],
    title: str,
    initial_camera: int = 0,
    initial_monitor: int = 0,
) -> tuple[int, int] | None:
    """カメラとモニタを選ぶダイアログを表示する。

    戻り値は (カメラの添字, モニタの添字)。キャンセル時はNone。
    """
    root = tk.Tk()
    root.withdraw()
    dialog = tk.Toplevel(root)
    dialog.title(title)
    dialog.resizable(False, False)

    def add_listbox(label_text, labels, initial):
        tk.Label(dialog, text=label_text).pack(anchor="w", padx=12, pady=(12, 4))
        # exportselection=Falseにしないと、片方のリストボックスを
        # 選択したときにもう片方の選択が解除されてしまう。
        listbox = tk.Listbox(
            dialog, width=56, height=min(len(labels), 10), exportselection=False
        )
        for label in labels:
            listbox.insert(tk.END, label)
        listbox.selection_set(initial)
        listbox.see(initial)
        listbox.pack(padx=12, pady=4)
        return listbox

    camera_labels = []
    for camera in cameras:
        label = f"{camera.index}: {camera.name}"
        if camera.vid is not None and camera.pid is not None:
            label += f" ({camera.vid:04X}:{camera.pid:04X})"
        camera_labels.append(label)

    camera_listbox = add_listbox(
        "カメラを選択してください:", camera_labels, initial_camera
    )
    monitor_listbox = add_listbox(
        "モニタを選択してください:", monitor_labels, initial_monitor
    )
    camera_listbox.focus_set()

    result: list[tuple[int, int]] = []

    def on_ok(_event=None):
        camera_selection = camera_listbox.curselection() or (initial_camera,)
        monitor_selection = monitor_listbox.curselection() or (initial_monitor,)
        result.append((camera_selection[0], monitor_selection[0]))
        dialog.destroy()

    def on_cancel(_event=None):
        dialog.destroy()

    buttons = tk.Frame(dialog)
    buttons.pack(pady=(12, 12))
    tk.Button(buttons, text="OK", width=10, command=on_ok).pack(side="left", padx=4)
    tk.Button(buttons, text="キャンセル", width=10, command=on_cancel).pack(
        side="left", padx=4
    )
    camera_listbox.bind("<Double-Button-1>", on_ok)
    monitor_listbox.bind("<Double-Button-1>", on_ok)
    dialog.bind("<Return>", on_ok)
    dialog.bind("<Escape>", on_cancel)
    dialog.protocol("WM_DELETE_WINDOW", on_cancel)
    dialog.grab_set()
    root.wait_window(dialog)
    root.destroy()
    return result[0] if result else None


def open_camera(
    camera_index: int = 0,
    req_width: int = 1280,
    req_height: int = 720,
    backend: int = cv2.CAP_ANY,
) -> tuple[cv2.VideoCapture, int, int]:
    """カメラを開き、実際に取得できるフレームの (cap, width, height) を返す。"""
    cap = cv2.VideoCapture(camera_index, backend)
    if not cap.isOpened():
        raise RuntimeError(f"カメラ（index={camera_index}）を開けませんでした")

    # カメラが対応していれば希望解像度を設定
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, req_width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, req_height)

    # 最初の1フレームを読んで実サイズを確定する
    for _ in range(10):
        ret, frame = cap.read()
        if ret and frame is not None and frame.size > 0:
            h, w = frame.shape[:2]
            return cap, w, h

    cap.release()
    raise RuntimeError("カメラから最初のフレームを取得できませんでした")


class TextRenderer:
    def __init__(self, width, height, font_path=None, font_size=32):
        self.font = self.BitmapFont(font_path, font_size)
        vs = shaders.compileShader(self.VERTEX_SHADER, GL_VERTEX_SHADER)
        fs = shaders.compileShader(self.FRAGMENT_SHADER, GL_FRAGMENT_SHADER)
        self.program = shaders.compileProgram(vs, fs)
        glDeleteShader(vs)
        glDeleteShader(fs)

        # 正射影行列（左上を(0,0)、右下を(width, height)とする）
        proj = np.array(
            [
                [2.0 / width, 0.0, 0.0, -1.0],
                [0.0, -2.0 / height, 0.0, 1.0],
                [0.0, 0.0, -1.0, 0.0],
                [0.0, 0.0, 0.0, 1.0],
            ],
            dtype=np.float32,
        )

        glUseProgram(self.program)
        glUniformMatrix4fv(
            glGetUniformLocation(self.program, "projection"), 1, GL_TRUE, proj
        )

        # VAO / VBO セットアップ（1文字＝6頂点×4float）
        self.vao = glGenVertexArrays(1)
        self.vbo = glGenBuffers(1)
        glBindVertexArray(self.vao)
        glBindBuffer(GL_ARRAY_BUFFER, self.vbo)
        glBufferData(GL_ARRAY_BUFFER, 6 * 4 * 4, None, GL_DYNAMIC_DRAW)
        glEnableVertexAttribArray(0)
        glVertexAttribPointer(0, 4, GL_FLOAT, GL_FALSE, 4 * 4, ctypes.c_void_p(0))
        glBindBuffer(GL_ARRAY_BUFFER, 0)
        glBindVertexArray(0)

    def render_text(self, text, x, y, scale=1.0, color=(1.0, 1.0, 1.0)):
        glUseProgram(self.program)
        glUniform3f(glGetUniformLocation(self.program, "textColor"), *color)
        glActiveTexture(GL_TEXTURE0)
        glBindTexture(GL_TEXTURE_2D, self.font.texture_id)
        glBindVertexArray(self.vao)

        w = self.font.cell_w * scale
        h = self.font.cell_h * scale

        for ch in text:
            if ch not in self.font.char_info:
                continue
            info = self.font.char_info[ch]

            # 四角形の頂点データ (pos_x, pos_y, tex_u, tex_v)
            vertices = np.array(
                [
                    x,
                    y + h,
                    info.u0,
                    info.v1,
                    x,
                    y,
                    info.u0,
                    info.v0,
                    x + w,
                    y,
                    info.u1,
                    info.v0,
                    x,
                    y + h,
                    info.u0,
                    info.v1,
                    x + w,
                    y,
                    info.u1,
                    info.v0,
                    x + w,
                    y + h,
                    info.u1,
                    info.v1,
                ],
                dtype=np.float32,
            )

            glBindBuffer(GL_ARRAY_BUFFER, self.vbo)
            glBufferSubData(GL_ARRAY_BUFFER, 0, vertices.nbytes, vertices)
            glDrawArrays(GL_TRIANGLES, 0, 6)

            # 次の文字へX座標を進める
            x += info.advance * scale

        glBindVertexArray(0)
        glBindTexture(GL_TEXTURE_2D, 0)

    __call__ = render_text

    def release(self) -> None:
        glDeleteBuffers(1, [self.vbo])
        glDeleteVertexArrays(1, [self.vao])
        glDeleteProgram(self.program)
        self.font.release()

    class BitmapFont:
        def __init__(self, font_path=None, font_size=32):
            self.font_size = font_size
            # フォント読み込み（指定がなければPillowのデフォルトフォントを使用）
            if font_path:
                font = ImageFont.truetype(font_path, font_size)
            else:
                font = ImageFont.load_default(size=font_size)

            # ASCII 32(' ') 〜 126('~') を対象にする
            self.chars = [chr(i) for i in range(32, 127)]
            cols = 16
            rows = (len(self.chars) + cols - 1) // cols

            # 1文字あたりのセルサイズ（余白込み）
            self.cell_w = font_size
            self.cell_h = int(font_size * 1.4)
            atlas_w = cols * self.cell_w
            atlas_h = rows * self.cell_h

            # グレースケール画像('L')に全文字を描画
            img = Image.new("L", (atlas_w, atlas_h), 0)
            draw = ImageDraw.Draw(img)
            self.char_info = {}

            for idx, ch in enumerate(self.chars):
                col = idx % cols
                row = idx // cols
                x = col * self.cell_w
                y = row * self.cell_h

                draw.text((x, y), ch, font=font, fill=255)
                # 文字の実際の幅（プロポーショナルフォント対応）
                advance = font.getlength(ch)

                self.char_info[ch] = self.CharInfo(
                    x / atlas_w,
                    y / atlas_h,
                    (x + self.cell_w) / atlas_w,
                    (y + self.cell_h) / atlas_h,
                    advance,
                )

            # OpenGLテクスチャ作成
            img_data = np.array(img, dtype=np.uint8)
            self.texture_id = glGenTextures(1)
            glBindTexture(GL_TEXTURE_2D, self.texture_id)
            glPixelStorei(GL_UNPACK_ALIGNMENT, 1)
            glTexImage2D(
                GL_TEXTURE_2D,
                0,
                GL_RED,
                atlas_w,
                atlas_h,
                0,
                GL_RED,
                GL_UNSIGNED_BYTE,
                img_data,
            )
            glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE)
            glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE)
            glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR)
            glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR)

        def release(self) -> None:
            glDeleteTextures([self.texture_id])

        CharInfo = collections.namedtuple("CharInfo", "u0 v0 u1 v1 advance")

    VERTEX_SHADER = """\
#version 330 core
layout (location = 0) in vec4 vertex; // <vec2 pos, vec2 tex>
out vec2 TexCoords;
uniform mat4 projection;

void main() {
    gl_Position = projection * vec4(vertex.xy, 0.0, 1.0);
    TexCoords = vertex.zw;
}
"""

    FRAGMENT_SHADER = """\
#version 330 core
in vec2 TexCoords;
out vec4 color;
uniform sampler2D text;
uniform vec3 textColor;

void main() {
    // Rチャンネルをアルファ値として使用
    float alpha = texture(text, TexCoords).r;
    color = vec4(textColor, alpha);
}
"""


class App:
    title = "loupe"
    mirror_enabled = False
    show_overlay = True
    copy = False
    capture = False
    # はんだ作業プリセット（Sキー）: 中央50%ズーム＋コントラスト強調。
    solder_preset = False
    # フリーズ表示（Fキー）: 押した時点のフレームを保持する。
    # プリセットとは独立に切り替えられる（作業中はライブ映像も要るため）。
    frozen = False

    SOLDER_ZOOM = 2.0
    SOLDER_CONTRAST = 1.4

    def run(self):
        try:
            self.main()
        except Exception as e:  # noqa: BLE001
            messagebox.showerror(self.title, str(e))

    def create_window(self, monitor):

        glfw.window_hint(glfw.DECORATED, glfw.FALSE)
        glfw.window_hint(glfw.RESIZABLE, glfw.FALSE)
        glfw.window_hint(glfw.CONTEXT_VERSION_MAJOR, 3)
        glfw.window_hint(glfw.CONTEXT_VERSION_MINOR, 3)
        glfw.window_hint(glfw.OPENGL_PROFILE, glfw.OPENGL_CORE_PROFILE)
        glfw.window_hint(glfw.OPENGL_FORWARD_COMPAT, True)

        mode = glfw.get_video_mode(monitor)
        xpos, ypos = glfw.get_monitor_pos(monitor)

        window = glfw.create_window(
            mode.size.width,
            mode.size.height,
            self.title,
            None,
            None,
        )
        if not window:
            glfw.terminate()
            raise RuntimeError("ウィンドウの作成に失敗しました")

        glfw.set_window_pos(window, xpos, ypos)

        glfw.make_context_current(window)
        glfw.swap_interval(1)
        glfw.set_key_callback(window, self.on_key)
        glfw.set_input_mode(window, glfw.CURSOR, glfw.CURSOR_HIDDEN)

        self.window = window
        return window

    def on_key(
        self,
        win: ctypes._Pointer[glfw._GLFWwindow],
        key: int,
        _scancode: int,
        action: int,
        mods: int,
    ) -> None:
        if key == glfw.KEY_ESCAPE and action == glfw.PRESS:
            glfw.set_window_should_close(win, True)

        if key == glfw.KEY_M and action == glfw.PRESS:
            self.mirror_enabled = not self.mirror_enabled

        if key == glfw.KEY_H and action == glfw.PRESS:
            self.show_overlay = not self.show_overlay

        if key == glfw.KEY_S and action == glfw.PRESS:
            self.solder_preset = not self.solder_preset

        if key == glfw.KEY_F and action == glfw.PRESS:
            self.frozen = not self.frozen

        if key == glfw.KEY_SPACE and action == glfw.PRESS:
            if mods & glfw.MOD_CONTROL:
                self.capture = True
            else:
                self.copy = True

    def get_cam_and_monitor(
        self, monitors
    ) -> tuple[CameraInfo, cv2.VideoCapture, int, int, object] | None:
        cameras = list_cameras()
        if not cameras:
            # 列挙できなかった場合は従来どおり番号を手入力する。
            camera_index = simpledialog.askinteger(
                title=self.title,
                prompt="カメラが見つかりませんでした。カメラ番号(0～)を入力:",
                minvalue=0,
                initialvalue=0,
            )
            if camera_index is None:
                return None
            cameras = [
                CameraInfo(
                    camera_index,
                    f"Camera {camera_index}",
                    None,
                    None,
                    None,
                    cv2.CAP_ANY,
                )
            ]

        monitor_labels = []
        for i, monitor in enumerate(monitors):
            name = glfw.get_monitor_name(monitor)
            if isinstance(name, bytes):
                name = name.decode(errors="replace")
            mode = glfw.get_video_mode(monitor)
            xpos, ypos = glfw.get_monitor_pos(monitor)
            monitor_labels.append(
                f"{i}: {name} {mode.size.width} x {mode.size.height} @ ({xpos}, {ypos})"
            )

        camera_choice = 0
        monitor_choice = 0
        while True:
            if len(cameras) > 1 or len(monitors) > 1:
                selection = choose_camera_and_monitor(
                    cameras,
                    monitor_labels,
                    self.title,
                    camera_choice,
                    monitor_choice,
                )
                if selection is None:
                    return None
                camera_choice, monitor_choice = selection
            camera = cameras[camera_choice]
            try:
                cap, img_w, img_h = open_camera(
                    camera.index, 1920, 1080, camera.backend
                )
            except RuntimeError as e:
                messagebox.showerror(self.title, str(e))
                if len(cameras) == 1 and len(monitors) == 1:
                    return None
                continue
            return camera, cap, img_w, img_h, monitors[monitor_choice]

    def main(self):
        if not glfw.init():
            raise RuntimeError("GLFWの初期化に失敗しました")

        cap = None
        quad = None
        uploader = None
        txrender = None
        stop_event = None
        worker_thread = None
        try:
            selection = self.get_cam_and_monitor(glfw.get_monitors())
            if not selection:
                return
            camera, cap, img_w, img_h, monitor = selection
            # オーバーレイ表示用フォントはASCIIのみ対応
            camera_name = camera.name.encode("ascii", "ignore").decode().strip()
            self.create_window(monitor)

            glClearColor(0.08, 0.08, 0.08, 1.0)
            fb_w, fb_h = glfw.get_framebuffer_size(self.window)
            glViewport(*compute_aspect_viewport(fb_w, fb_h, img_w, img_h))

            quad = FullscreenQuad()
            uploader = FastCoreTextureUploader(img_w, img_h)
            txrender = TextRenderer(fb_w, fb_h)

            def draw_text(s: str, x: int, y: int, color=(0, 1, 0)):
                txrender(s, x + 1, y + 1, 1, (0, 0, 0))
                txrender(s, x, y, 1, color)

            Notice = collections.namedtuple(
                "Notice", "text expiry color", defaults=[(0, 1, 0)]
            )
            notification: collections.deque[Notice] = collections.deque()

            def notify(text, color=(0, 1, 0)):
                notification.append(Notice(text, time.time() + 3, color))

            frame_buffer = LatestFrameBuffer()
            stop_event = threading.Event()
            disconnect_event = threading.Event()
            worker_thread = threading.Thread(
                target=camera_worker,
                args=(cap, (img_h, img_w), frame_buffer, stop_event, disconnect_event),
                daemon=True,
            )
            worker_thread.start()

            last_frame_id = 0
            last_frame_at = time.time()
            disconnect_notified = False
            displayed_frame = None
            prev_solder_preset = False
            prev_frozen = False

            # 文字の背景透過のためにアルファブレンドを有効化
            glEnable(GL_BLEND)
            glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA)

            while not glfw.window_should_close(self.window):
                glfw.poll_events()

                if self.solder_preset != prev_solder_preset:
                    prev_solder_preset = self.solder_preset
                    notify(
                        "Solder preset ON (zoom x2, contrast)."
                        if self.solder_preset
                        else "Solder preset OFF."
                    )
                if self.frozen != prev_frozen:
                    prev_frozen = self.frozen
                    notify("Frozen." if self.frozen else "Live.")

                frame, last_frame_id = frame_buffer.get_if_updated(last_frame_id)
                if frame is not None:
                    last_frame_at = time.time()
                    if not self.frozen:
                        # フリーズ中はテクスチャを更新せず、押した時点の
                        # フレームを表示し続ける。フレームの消費自体は
                        # 続けるので、解除時は最新フレームへすぐ戻る。
                        displayed_frame = frame
                        uploader.update(frame)
                if displayed_frame is not None and (self.copy or self.capture):
                    # フリーズ中は表示中の（凍結した）フレームを対象にする。
                    if self.copy:
                        self.copy = False
                        try:
                            im = cv2.cvtColor(displayed_frame, cv2.COLOR_BGR2RGB)
                            pyperclipimg.copy(Image.fromarray(im))
                        except Exception:  # noqa: BLE001
                            notify("Copy failed.", (1, 0.8, 0))
                        else:
                            notify("Frame has been copied.")
                    if self.capture:
                        self.capture = False
                        stamp = int(time.time() * 1000)
                        name = f"{stamp}.jpg"
                        while os.path.exists(name):
                            stamp += 1
                            name = f"{stamp}.jpg"
                        try:
                            saved = cv2.imwrite(name, displayed_frame)
                        except Exception:  # noqa: BLE001
                            saved = False
                        if saved:
                            notify(f"{name} saved.")
                        else:
                            notify("Save failed.", (1, 0.8, 0))

                # カメラ切断の検知（読み取り失敗の継続、または
                # cap.read()が戻らずフレームが止まった場合）
                if not disconnect_notified and (
                    disconnect_event.is_set() or time.time() - last_frame_at > 3
                ):
                    disconnect_notified = True
                    notification.append(
                        Notice(
                            "Camera disconnected.",
                            float("inf"),
                            (1, 0.2, 0.2),
                        )
                    )
                if disconnect_notified:
                    # 切断中のコピー・保存要求は残さない。
                    self.copy = False
                    self.capture = False

                glClear(GL_COLOR_BUFFER_BIT)
                quad.draw(
                    uploader.tex_id,
                    self.mirror_enabled,
                    zoom=self.SOLDER_ZOOM if self.solder_preset else 1.0,
                    contrast=self.SOLDER_CONTRAST if self.solder_preset else 1.0,
                )

                # プリセット／フリーズ状態はオーバーレイ表示の有無に
                # かかわらず常に見えるようにする。
                state_labels = []
                if self.solder_preset:
                    state_labels.append("SOLDER x2")
                if self.frozen:
                    state_labels.append("FROZEN")
                if state_labels:
                    draw_text(
                        "  ".join(state_labels), 16, fb_h - 112, (1, 0.85, 0.2)
                    )
                if self.show_overlay:
                    draw_text(
                        f"{camera_name} {img_w} x {img_h} {last_frame_id}",
                        16,
                        fb_h - 64,
                    )
                for i, item in enumerate(notification):
                    draw_text(item.text, 16, 16 + i * 24, item.color)

                glfw.swap_buffers(self.window)

                now = time.time()
                notification = collections.deque(
                    item for item in notification if now < item.expiry
                )
        finally:
            if stop_event is not None:
                stop_event.set()
            if worker_thread is not None:
                worker_thread.join(timeout=2.0)
            for obj in (uploader, quad, txrender):
                if obj is not None:
                    obj.release()
            glfw.terminate()
            if cap is not None:
                cap.release()


def main():
    App().run()

if __name__ == "__main__":
    main()
