import ctypes
import threading
from tkinter import messagebox, simpledialog

import cv2
import glfw
import numpy as np
from OpenGL.GL import *
from OpenGL.GL import shaders

VERTEX_SHADER_SRC = """
#version 330 core
layout (location = 0) in vec2 aPos;
layout (location = 1) in vec2 aTexCoord;

out vec2 vTexCoord;

void main() {
    gl_Position = vec4(aPos, 0.0, 1.0);
    vTexCoord = aTexCoord;
}
"""

FRAGMENT_SHADER_SRC = """
#version 330 core
in vec2 vTexCoord;
out vec4 FragColor;

uniform sampler2D uTexture;
uniform bool uMirror;

void main() {
    float u = uMirror ? (1.0 - vTexCoord.x) : vTexCoord.x;
    // NumPy配列（左上原点）に合わせてY軸を反転してサンプリング
    float v = 1.0 - vTexCoord.y;
    // OpenCVのBGR順データをフラグメントシェーダでRGB順へ変換
    vec3 bgr = texture(uTexture, vec2(u, v)).rgb;
    FragColor = vec4(bgr.bgr, 1.0);
}
"""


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
) -> None:
    """別スレッドで継続的にcap.read()を実行し、最新フレームを格納する。"""
    while not stop_event.is_set():
        ret, frame = cap.read()
        if not ret or frame is None or frame.size == 0:
            continue
        if frame.shape[:2] != expected_shape:
            continue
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

    def draw(self) -> None:
        glBindVertexArray(self.vao)
        glDrawArrays(GL_TRIANGLES, 0, 6)
        glBindVertexArray(0)

    def release(self) -> None:
        glDeleteBuffers(1, [self.vbo])
        glDeleteVertexArrays(1, [self.vao])


def create_shader_program() -> int:
    """頂点・フラグメントシェーダをコンパイルしてリンクする。"""
    vs = shaders.compileShader(VERTEX_SHADER_SRC, GL_VERTEX_SHADER)
    fs = shaders.compileShader(FRAGMENT_SHADER_SRC, GL_FRAGMENT_SHADER)
    program = shaders.compileProgram(vs, fs)
    glDeleteShader(vs)
    glDeleteShader(fs)

    glUseProgram(program)
    loc = glGetUniformLocation(program, "uTexture")
    if loc != -1:
        glUniform1i(loc, 0)
    glUseProgram(0)
    return program


def open_camera(
    camera_index: int = 0,
    req_width: int = 1280,
    req_height: int = 720,
) -> tuple[cv2.VideoCapture, int, int]:
    """カメラを開き、実際に取得できるフレームの (cap, width, height) を返す。"""
    cap = cv2.VideoCapture(camera_index)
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


class App:
    title = "OpenCV Camera in OpenGL"
    mirror_enabled = False

    def run(self):
        try:
            self.main()
        except Exception as e:  # noqa: BLE001
            messagebox.showerror(self.title, str(e))

    def create_window(self):
        if not glfw.init():
            raise RuntimeError("GLFWの初期化に失敗しました")

        monitors = glfw.get_monitors()
        monitor_index = 0
        if len(monitors) > 1:
            last = len(monitors) - 1
            monitor_index = (
                simpledialog.askinteger(
                    title=self.title,
                    prompt=f"モニタ番号(0～{last})を入力:",
                    minvalue=0,
                    maxvalue=last,
                    initialvalue=0,
                )
                or 0
            )

        monitor = monitors[monitor_index]
        # monitor = glfw.get_primary_monitor()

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

    def on_key(self, win: ctypes._Pointer[glfw._GLFWwindow], key: int, _scancode: int, action: int, _mods: int) -> None:
        if key == glfw.KEY_ESCAPE and action == glfw.PRESS:
            glfw.set_window_should_close(win, True)

        if key == glfw.KEY_M and action == glfw.PRESS:
            self.mirror_enabled = not self.mirror_enabled

    def main(self):
        camera_index = simpledialog.askinteger(
            title=self.title,
            prompt="カメラ番号(0～)を入力:",
            minvalue=0,
            initialvalue=0,
        )
        if camera_index is None:
            return
        cap, img_w, img_h = open_camera(camera_index, 1920, 1080)
        # messagebox.showinfo(self.title, f"{img_w}x{img_h}")

        self.create_window()

        glClearColor(0.08, 0.08, 0.08, 1.0)
        fb_w, fb_h = glfw.get_framebuffer_size(self.window)
        glViewport(*compute_aspect_viewport(fb_w, fb_h, img_w, img_h))

        program = create_shader_program()
        mirror_loc = glGetUniformLocation(program, "uMirror")
        quad = FullscreenQuad()
        uploader = FastCoreTextureUploader(img_w, img_h)

        frame_buffer = LatestFrameBuffer()
        stop_event = threading.Event()
        worker_thread = threading.Thread(
            target=camera_worker,
            args=(cap, (img_h, img_w), frame_buffer, stop_event),
            daemon=True,
        )
        worker_thread.start()

        last_frame_id = 0

        try:
            while not glfw.window_should_close(self.window):
                glfw.poll_events()

                frame, last_frame_id = frame_buffer.get_if_updated(last_frame_id)
                if frame is not None:
                    uploader.update(frame)

                glClear(GL_COLOR_BUFFER_BIT)
                glUseProgram(program)
                if mirror_loc != -1:
                    glUniform1i(mirror_loc, 1 if self.mirror_enabled else 0)
                glActiveTexture(GL_TEXTURE0)
                glBindTexture(GL_TEXTURE_2D, uploader.tex_id)
                quad.draw()
                glBindTexture(GL_TEXTURE_2D, 0)
                glUseProgram(0)
                glfw.swap_buffers(self.window)
        finally:
            stop_event.set()
            worker_thread.join(timeout=2.0)
            uploader.release()
            quad.release()
            glDeleteProgram(program)
            glfw.terminate()
            cap.release()


def main():
    App().run()
