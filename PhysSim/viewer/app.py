"""Viewer application: parameters, stepping control and the glfw main loop."""
import time

import glfw
import imgui
from imgui.integrations.glfw import GlfwRenderer
from OpenGL.GL import GL_COLOR_BUFFER_BIT, GL_DEPTH_BUFFER_BIT, glClear, glViewport

from physsim import METHODS, SCENES, MassSpringSim
from physsim.config import DEFAULTS
from viewer import gui, render
from viewer.camera import Camera
from viewer.config import DRAG_K, DT, FPS, H, STEP_TIMEOUT, W
from viewer.input import Input


class App:
    def __init__(self, res=5, scene="beam2d"):
        self.res = res
        if not glfw.init():
            raise RuntimeError("glfw.init() failed")
        glfw.window_hint(glfw.VISIBLE, glfw.FALSE)  # shown after numba warm-up
        self.window = glfw.create_window(W, H, "PhysSim", None, None)
        glfw.make_context_current(self.window)
        glfw.swap_interval(1)

        imgui.create_context()
        self.gui = GlfwRenderer(self.window, attach_callbacks=False)
        self.cam = Camera()
        self.input = Input(self, self.window, self.gui)

        self.scene_key, self.scene = scene, SCENES[scene]
        self.__dict__.update(self.defaults)
        self.paused = True
        self.wire = False
        self.drag_idx = None
        self.drag_target = None
        self.fps = 0.0
        self.step_ms = 0.0
        self.nsteps = 0
        print("Compiling solvers with numba (first run only)...", flush=True)
        self.build()
        glfw.show_window(self.window)

    @property
    def defaults(self):
        d = {**DEFAULTS, **self.scene.DEFAULTS}
        d["substeps"] = self.default_substeps(getattr(self, "method", d["method"]))
        return d

    def default_substeps(self, method):
        return getattr(self.scene, "SUBSTEPS", {}).get(
            method, self.scene.DEFAULTS.get("substeps", DEFAULTS["substeps"]))

    def build(self):
        self.mesh = self.scene.build(self.res)
        self.sim = MassSpringSim(self.mesh)
        for m in range(len(METHODS)):  # numba warm-up
            self.sim.advance(m, DT, self.k, self.k_pbd, self.gravity, 1)
        self.cam.set(self.scene.CAMERA, self.scene.VIEW == "3d")
        self.reset_sim()

    def set_scene(self, key):
        """Switch scene: rebuild and restore that scene's initial parameters (method kept)."""
        self.scene_key, self.scene = key, SCENES[key]
        self.build()
        self.init()

    def set_method(self, m):
        """Switch method: restore the initial parameters for that method and reset."""
        self.method = m
        self.init()

    def reset(self):
        """Reset button: simulation back to the initial state, paused (parameters kept)."""
        self.paused = True
        self.reset_sim()

    def init(self):
        """Init button: initial parameters + initial state, paused (method kept)."""
        method = getattr(self, "method", self.defaults["method"])
        self.__dict__.update(self.defaults)
        self.method = method
        self.paused = True
        self.reset_sim()

    def reset_sim(self):
        """Back to the rest shape, keeping the current parameters."""
        self.sim.reset()
        self.drag_idx = None
        self.step_ms = 0.0
        self.nsteps = 0
        self.sub_idx = 0  # substeps already done inside the current step
        self.timeout_msg = ""

    def _advance(self, count):
        self.sim.drag = (None if self.drag_idx is None
                         else (self.drag_idx, self.drag_target, DRAG_K))
        k = float("inf") if self.method == 3 and self.rigid else self.k  # XPBD: alpha = 1/(k h^2) = 0
        self.sim.advance(self.method, DT / self.substeps, k, self.k_pbd, self.gravity,
                         self.iters, count)
        if self.sim.exploded:
            print(f"Simulation exploded at t = {self.sim.t:.3f} s "
                  f"({METHODS[self.method]}, h = {DT / self.substeps:.3g} s). Press Reset.", flush=True)

    def do_step(self):
        """Advance to the end of the current step (all remaining substeps).
        Runs in chunks; if the step takes longer than STEP_TIMEOUT it stops, pauses and
        keeps the substep position so Step / Play continues from there."""
        if self.sim.exploded:
            return
        full = self.sub_idx == 0
        chunk = 1
        t0 = time.perf_counter()
        while self.sub_idx < self.substeps and not self.sim.exploded:
            n = min(chunk, self.substeps - self.sub_idx)
            tc = time.perf_counter()
            self._advance(n)
            self.sub_idx += n
            per_sub = (time.perf_counter() - tc) / n
            chunk = max(1, int(0.05 / max(per_sub, 1e-6)))  # check the clock every ~50 ms
            if self.sub_idx < self.substeps and time.perf_counter() - t0 > STEP_TIMEOUT:
                self.paused = True
                self.timeout_msg = (f"timeout (> {STEP_TIMEOUT:g} s): paused at "
                                    f"{self.sub_idx}/{self.substeps}")
                break
        ms = (time.perf_counter() - t0) * 1e3
        if self.sub_idx < self.substeps:
            return
        if full:  # only time complete steps
            self.step_ms = ms
        self.sub_idx = 0
        self.nsteps += 1

    def do_substep(self):
        """Advance a single substep h = dt / substeps."""
        if self.sim.exploded:
            return
        self._advance(1)
        self.sub_idx += 1
        if self.sub_idx >= self.substeps:
            self.sub_idx = 0
            self.nsteps += 1

    def frame(self):
        """One displayed frame: input, one sim step (if playing), panel, scene."""
        glfw.poll_events()
        self.gui.process_inputs()
        if not self.paused:
            self.do_step()
        gui.draw_panel(self)
        fw, fh = glfw.get_framebuffer_size(self.window)
        glViewport(0, 0, fw, fh)
        glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT)
        self.cam.apply(*glfw.get_window_size(self.window))
        render.draw(self)
        self.gui.render(imgui.get_draw_data())
        glfw.swap_buffers(self.window)

    def run(self):
        render.gl_init()
        last = time.perf_counter()
        while not glfw.window_should_close(self.window):
            self.frame()
            # cap at FPS
            now = time.perf_counter()
            wait = 1.0 / FPS - (now - last)
            if wait > 0:
                time.sleep(wait)
            now = time.perf_counter()
            dt, last = now - last, now
            self.fps = 1.0 / dt if self.fps == 0 else 0.9 * self.fps + 0.1 / dt
        self.gui.shutdown()
        glfw.terminate()
