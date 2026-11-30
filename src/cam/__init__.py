import ctypes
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

void main() {
    // NumPy配列（左上原点）に合わせてY軸を反転してサンプリング
    vec2 flippedTexCoord = vec2(vTexCoord.x, 1.0 - vTexCoord.y);
    // OpenCVのBGR順データをフラグメントシェーダでRGB順へ変換
    vec3 bgr = texture(uTexture, flippedTexCoord).rgb;
    FragColor = vec4(bgr.bgr, 1.0);
}
"""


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
        next_pbo = self.pbo_ids[(self.index + 1) % 2]
        self.index = (self.index + 1) % 2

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


def cam_main() -> None:
    camera_index = simpledialog.askinteger(
        title="カメラ",
        prompt="カメラ番号(0～)を入力:",
        minvalue=0,
        initialvalue=0,
    )
    if camera_index is None:
        return

    cap, img_w, img_h = open_camera(
        camera_index=camera_index, req_width=1920, req_height=1080
    )

    if not glfw.init():
        cap.release()
        raise RuntimeError("GLFWの初期化に失敗しました")

    glfw.window_hint(glfw.CONTEXT_VERSION_MAJOR, 3)
    glfw.window_hint(glfw.CONTEXT_VERSION_MINOR, 3)
    glfw.window_hint(glfw.OPENGL_PROFILE, glfw.OPENGL_CORE_PROFILE)
    glfw.window_hint(glfw.OPENGL_FORWARD_COMPAT, True)

    monitor = glfw.get_primary_monitor()
    mode = glfw.get_video_mode(monitor)
    xpos, ypos = glfw.get_monitor_pos(monitor)

    glfw.window_hint(glfw.DECORATED, glfw.FALSE)
    glfw.window_hint(glfw.RESIZABLE, glfw.FALSE)
    window = glfw.create_window(
        mode.size.width,
        mode.size.height,
        "OpenCV Camera in OpenGL (BGR Shader)",
        None,
        None,
    )
    if not window:
        glfw.terminate()
        cap.release()
        raise RuntimeError("ウィンドウの作成に失敗しました")

    glfw.set_window_pos(window, xpos, ypos)
    glfw.make_context_current(window)
    glfw.swap_interval(1)

    program = create_shader_program()
    quad = FullscreenQuad()
    uploader = FastCoreTextureUploader(img_w, img_h)

    fb_w, fb_h = glfw.get_framebuffer_size(window)
    glViewport(0, 0, fb_w, fb_h)
    glClearColor(0.08, 0.08, 0.08, 1.0)

    vp_x, vp_y, vp_w, vp_h = compute_aspect_viewport(fb_w, fb_h, img_w, img_h)
    glViewport(vp_x, vp_y, vp_w, vp_h)

    try:
        while not glfw.window_should_close(window):
            glfw.poll_events()
            # Escキーで終了
            if glfw.get_key(window, glfw.KEY_ESCAPE) == glfw.PRESS:
                glfw.set_window_should_close(window, True)

            ret, frame = cap.read()
            if ret and frame is not None and frame.shape[:2] == (img_h, img_w):
                uploader.update(frame)

            glClear(GL_COLOR_BUFFER_BIT)

            glUseProgram(program)
            glActiveTexture(GL_TEXTURE0)
            glBindTexture(GL_TEXTURE_2D, uploader.tex_id)
            quad.draw()
            glBindTexture(GL_TEXTURE_2D, 0)
            glUseProgram(0)

            glfw.swap_buffers(window)
    finally:
        uploader.release()
        quad.release()
        glDeleteProgram(program)
        glfw.terminate()
        cap.release()


def main():
    try:
        cam_main()
    except Exception as e:  # noqa: BLE001
        messagebox.showerror("カメラ", str(e))


if __name__ == "__main__":
    main()
