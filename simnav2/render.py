from __future__ import annotations

from dataclasses import dataclass

import glfw
import numpy as np
from OpenGL.GL import (
    GL_COLOR_BUFFER_BIT,
    GL_DEPTH_BUFFER_BIT,
    GL_DEPTH_TEST,
    GL_LINEAR,
    GL_LINE_LOOP,
    GL_MODELVIEW,
    GL_PROJECTION,
    GL_QUADS,
    GL_RGB,
    GL_TEXTURE_2D,
    GL_TEXTURE_MAG_FILTER,
    GL_TEXTURE_MIN_FILTER,
    GL_UNSIGNED_BYTE,
    glBegin,
    glBindTexture,
    glClear,
    glClearColor,
    glColor3f,
    glDeleteTextures,
    glDisable,
    glEnable,
    glEnd,
    glGenTextures,
    glLineWidth,
    glLoadIdentity,
    glMatrixMode,
    glOrtho,
    glTexCoord2f,
    glTexImage2D,
    glTexParameteri,
    glTexSubImage2D,
    glVertex2f,
    glViewport,
)


@dataclass
class HUDData:
    fps: float
    mode: str
    cmd_vx: float
    cmd_vy: float
    cmd_yaw: float
    hands_loaded: bool
    fpv_enabled: bool


class _Texture:
    def __init__(self, width: int, height: int) -> None:
        self.texture_id = glGenTextures(1)
        self.width = width
        self.height = height
        glBindTexture(GL_TEXTURE_2D, self.texture_id)
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR)
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR)
        glTexImage2D(
            GL_TEXTURE_2D,
            0,
            GL_RGB,
            width,
            height,
            0,
            GL_RGB,
            GL_UNSIGNED_BYTE,
            None,
        )

    def update(self, frame_rgb: np.ndarray) -> None:
        frame = np.ascontiguousarray(np.flipud(frame_rgb))
        h, w, _ = frame.shape
        glBindTexture(GL_TEXTURE_2D, self.texture_id)
        if h != self.height or w != self.width:
            self.width = w
            self.height = h
            glTexImage2D(
                GL_TEXTURE_2D,
                0,
                GL_RGB,
                w,
                h,
                0,
                GL_RGB,
                GL_UNSIGNED_BYTE,
                frame,
            )
        else:
            glTexSubImage2D(GL_TEXTURE_2D, 0, 0, 0, w, h, GL_RGB, GL_UNSIGNED_BYTE, frame)

    def close(self) -> None:
        glDeleteTextures([self.texture_id])


class GameWindowRenderer:
    def __init__(
        self,
        width: int = 1280,
        height: int = 720,
        inset_width: int = 320,
        inset_height: int = 180,
        inset_padding: int = 14,
        fullscreen: bool = False,
    ) -> None:
        if not glfw.init():
            raise RuntimeError("GLFW initialization failed")

        glfw.window_hint(glfw.VISIBLE, glfw.TRUE)
        glfw.window_hint(glfw.FOCUSED, glfw.TRUE)
        glfw.window_hint(glfw.FLOATING, glfw.TRUE)

        self.width = width
        self.height = height
        self.inset_width = inset_width
        self.inset_height = inset_height
        self.inset_padding = inset_padding

        monitor = None
        if fullscreen:
            monitor = glfw.get_primary_monitor()
            mode = glfw.get_video_mode(monitor) if monitor else None
            if mode is not None:
                width = mode.size.width
                height = mode.size.height
                self.width = width
                self.height = height

        self.window = glfw.create_window(width, height, "G1 Game", monitor, None)
        if not self.window:
            glfw.terminate()
            raise RuntimeError("Unable to create GLFW window")

        if not fullscreen:
            glfw.set_window_pos(self.window, 80, 80)
        glfw.show_window(self.window)
        glfw.focus_window(self.window)
        glfw.request_window_attention(self.window)

        glfw.make_context_current(self.window)
        glfw.swap_interval(1)

        glDisable(GL_DEPTH_TEST)
        glEnable(GL_TEXTURE_2D)
        glClearColor(0.06, 0.07, 0.09, 1.0)

        self.main_tex = _Texture(width, height)
        self.fpv_tex = _Texture(inset_width, inset_height)

        pos = glfw.get_window_pos(self.window)
        size = glfw.get_window_size(self.window)
        print(f"GLFW window created at x={pos[0]} y={pos[1]} size={size[0]}x{size[1]}")

    def set_window_title(self, title: str) -> None:
        glfw.set_window_title(self.window, title)

    def should_close(self) -> bool:
        return glfw.window_should_close(self.window)

    def render(self, main_frame: np.ndarray, fpv_frame: np.ndarray | None, show_fpv: bool, hud: HUDData) -> None:
        glfw.make_context_current(self.window)
        fb_w, fb_h = glfw.get_framebuffer_size(self.window)
        if fb_w <= 0 or fb_h <= 0:
            # Window can transiently report 0x0 while minimizing/restoring on some systems.
            return
        self.width = fb_w
        self.height = fb_h
        glViewport(0, 0, fb_w, fb_h)

        glMatrixMode(GL_PROJECTION)
        glLoadIdentity()
        glOrtho(-1.0, 1.0, -1.0, 1.0, -1.0, 1.0)
        glMatrixMode(GL_MODELVIEW)
        glLoadIdentity()

        glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT)
        self.main_tex.update(main_frame)
        self._draw_textured_quad(self.main_tex.texture_id, -1.0, -1.0, 1.0, 1.0)

        if show_fpv and fpv_frame is not None:
            self.fpv_tex.update(fpv_frame)
            left, right, bottom, top = self._inset_rect_ndc(fb_w, fb_h)
            self._draw_textured_quad(self.fpv_tex.texture_id, left, bottom, right, top)
            self._draw_border(left, bottom, right, top)

        glfw.swap_buffers(self.window)

    def close(self) -> None:
        glfw.make_context_current(self.window)
        try:
            self.main_tex.close()
            self.fpv_tex.close()
        finally:
            glfw.destroy_window(self.window)
            glfw.terminate()

    def _draw_textured_quad(self, texture_id: int, left: float, bottom: float, right: float, top: float) -> None:
        glColor3f(1.0, 1.0, 1.0)
        glBindTexture(GL_TEXTURE_2D, texture_id)
        glBegin(GL_QUADS)
        glTexCoord2f(0.0, 0.0)
        glVertex2f(left, bottom)
        glTexCoord2f(1.0, 0.0)
        glVertex2f(right, bottom)
        glTexCoord2f(1.0, 1.0)
        glVertex2f(right, top)
        glTexCoord2f(0.0, 1.0)
        glVertex2f(left, top)
        glEnd()

    def _draw_border(self, left: float, bottom: float, right: float, top: float) -> None:
        glBindTexture(GL_TEXTURE_2D, 0)
        glColor3f(0.95, 0.95, 0.95)
        glLineWidth(1.5)
        glBegin(GL_LINE_LOOP)
        glVertex2f(left, bottom)
        glVertex2f(right, bottom)
        glVertex2f(right, top)
        glVertex2f(left, top)
        glEnd()

    def _draw_hud_bars(self, hud: HUDData) -> None:
        # A minimal visual HUD bar block; textual HUD is in window title + console.
        glBindTexture(GL_TEXTURE_2D, 0)

        base_left = -0.95
        base_top = 0.92
        width = 0.38
        bar_h = 0.03
        gap = 0.012

        # Background panel
        self._draw_solid_rect(base_left - 0.01, base_top - 3 * (bar_h + gap) - 0.02, base_left + width + 0.02, base_top + 0.03, (0.05, 0.05, 0.06))

        vx_norm = np.clip((hud.cmd_vx + 1.7) / 3.4, 0.0, 1.0)
        vy_norm = np.clip((hud.cmd_vy + 1.4) / 2.8, 0.0, 1.0)
        yaw_norm = np.clip((hud.cmd_yaw + 1.6) / 3.2, 0.0, 1.0)

        self._draw_progress_bar(base_left, base_top, width, bar_h, vx_norm, (0.24, 0.74, 0.46))
        self._draw_progress_bar(base_left, base_top - (bar_h + gap), width, bar_h, vy_norm, (0.28, 0.58, 0.86))
        self._draw_progress_bar(base_left, base_top - 2 * (bar_h + gap), width, bar_h, yaw_norm, (0.88, 0.52, 0.28))

        if hud.hands_loaded:
            self._draw_solid_rect(0.74, 0.91, 0.96, 0.96, (0.16, 0.52, 0.28))
        else:
            self._draw_solid_rect(0.74, 0.91, 0.96, 0.96, (0.52, 0.2, 0.18))

        if hud.mode == "B":
            self._draw_solid_rect(0.74, 0.84, 0.96, 0.89, (0.26, 0.48, 0.85))
        else:
            self._draw_solid_rect(0.74, 0.84, 0.96, 0.89, (0.72, 0.46, 0.2))

        if hud.fpv_enabled:
            self._draw_solid_rect(0.74, 0.77, 0.96, 0.82, (0.62, 0.62, 0.62))
        else:
            self._draw_solid_rect(0.74, 0.77, 0.96, 0.82, (0.22, 0.22, 0.22))

    def _draw_progress_bar(
        self, left: float, top: float, width: float, height: float, ratio: float, color: tuple[float, float, float]
    ) -> None:
        self._draw_solid_rect(left, top - height, left + width, top, (0.12, 0.13, 0.14))
        self._draw_solid_rect(left, top - height, left + width * ratio, top, color)

    def _draw_solid_rect(self, left: float, bottom: float, right: float, top: float, color: tuple[float, float, float]) -> None:
        glColor3f(color[0], color[1], color[2])
        glBegin(GL_QUADS)
        glVertex2f(left, bottom)
        glVertex2f(right, bottom)
        glVertex2f(right, top)
        glVertex2f(left, top)
        glEnd()

    def _inset_rect_ndc(self, fb_w: int, fb_h: int) -> tuple[float, float, float, float]:
        inset_w = min(self.inset_width, max(120, fb_w // 2))
        inset_h = min(self.inset_height, max(80, fb_h // 2))
        pad = self.inset_padding

        left_px = fb_w - inset_w - pad
        right_px = fb_w - pad
        top_px = fb_h - pad
        bottom_px = fb_h - inset_h - pad

        left = 2.0 * left_px / fb_w - 1.0
        right = 2.0 * right_px / fb_w - 1.0
        top = 2.0 * top_px / fb_h - 1.0
        bottom = 2.0 * bottom_px / fb_h - 1.0
        return left, right, bottom, top
