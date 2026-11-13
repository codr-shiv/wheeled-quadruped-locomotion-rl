"""Fullscreen MuJoCo view with a text caption (dev driver ``--fullscreen``).

Own GLFW window on the primary monitor, rendered from the driver's main loop
(same interface the driver uses on mujoco.viewer's passive handle: ``cam``,
``sync()``, ``is_running()``, ``close()``), plus ``caption`` = (labels, values)
drawn top-left. Keys: Esc/Q close, +/- zoom, Left/Right orbit, C toggles a
side / chase camera.
"""
from __future__ import annotations

import glfw
import mujoco


class FullscreenViewer:
    def __init__(self, model, data, track_body: int, title: str = "DHAV-Hy MuJoCo"):
        if not glfw.init():
            raise RuntimeError("glfw.init() failed")
        mon = glfw.get_primary_monitor()
        mode = glfw.get_video_mode(mon)
        glfw.window_hint(glfw.SAMPLES, 4)
        self.win = glfw.create_window(mode.size.width, mode.size.height, title, mon, None)
        if not self.win:
            glfw.terminate()
            raise RuntimeError("could not open a fullscreen window")
        glfw.make_context_current(self.win)
        glfw.swap_interval(0)  # never block the sim on vsync
        self.m, self.d = model, data
        self.scn = mujoco.MjvScene(model, maxgeom=20000)
        self.ctx = mujoco.MjrContext(model, mujoco.mjtFontScale.mjFONTSCALE_150)
        self.opt = mujoco.MjvOption()
        self.pert = mujoco.MjvPerturb()
        self.cam = mujoco.MjvCamera()
        self.cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
        self.cam.trackbodyid = track_body
        self.cam.distance = 3.2
        self.cam.elevation = -15.0
        self.cam.azimuth = 120.0  # behind-left of a +x run
        self.caption: tuple[str, str] = ("", "")
        glfw.set_key_callback(self.win, self._key)

    def _key(self, win, key, scancode, action, mods):
        if action not in (glfw.PRESS, glfw.REPEAT):
            return
        if key in (glfw.KEY_ESCAPE, glfw.KEY_Q):
            glfw.set_window_should_close(win, True)
        elif key in (glfw.KEY_EQUAL, glfw.KEY_KP_ADD):
            self.cam.distance = max(1.0, self.cam.distance * 0.9)
        elif key in (glfw.KEY_MINUS, glfw.KEY_KP_SUBTRACT):
            self.cam.distance = min(20.0, self.cam.distance / 0.9)
        elif key == glfw.KEY_LEFT:
            self.cam.azimuth += 10.0
        elif key == glfw.KEY_RIGHT:
            self.cam.azimuth -= 10.0
        elif key == glfw.KEY_C:
            self.cam.azimuth = 90.0 if abs(self.cam.azimuth - 90.0) > 1 else 180.0

    # driver-facing API -----------------------------------------------------
    def is_running(self) -> bool:
        return self.win is not None and not glfw.window_should_close(self.win)

    def sync(self) -> None:
        if not self.is_running():
            return
        w, h = glfw.get_framebuffer_size(self.win)
        vp = mujoco.MjrRect(0, 0, w, h)
        mujoco.mjv_updateScene(self.m, self.d, self.opt, self.pert, self.cam,
                               mujoco.mjtCatBit.mjCAT_ALL, self.scn)
        mujoco.mjr_render(vp, self.scn, self.ctx)
        labels, values = self.caption
        if labels:
            mujoco.mjr_overlay(mujoco.mjtFont.mjFONT_NORMAL, mujoco.mjtGridPos.mjGRID_TOPLEFT,
                               vp, labels, values, self.ctx)
        mujoco.mjr_overlay(mujoco.mjtFont.mjFONT_NORMAL, mujoco.mjtGridPos.mjGRID_BOTTOMRIGHT,
                           vp, "Esc/Q quit   +/- zoom   <-/-> orbit   C side/chase", "", self.ctx)
        glfw.swap_buffers(self.win)
        glfw.poll_events()

    def close(self) -> None:
        if self.win is not None:
            glfw.destroy_window(self.win)
            self.win = None
            glfw.terminate()
