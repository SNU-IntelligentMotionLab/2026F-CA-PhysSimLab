"""Viewer application: parameters, stepping and the glfw main loop."""
import time

import glfw
import imgui
import numpy as np
from imgui.integrations.glfw import GlfwRenderer
from OpenGL.GL import GL_COLOR_BUFFER_BIT, GL_DEPTH_BUFFER_BIT, glClear, glViewport

from softbodysim import SoftBody, asset_names
from softbodysim.config import DEFAULTS
from viewer import gui, render
from viewer.camera import Camera
from viewer.config import CAMERA, DRAG_K, DT, FPS, H, STEP_TIMEOUT, W
from viewer.input import Input


class App:
    def __init__(self):
        if not glfw.init():
            raise RuntimeError("glfw.init() failed")
        glfw.window_hint(glfw.VISIBLE, glfw.FALSE)  # shown after numba warm-up
        self.window = glfw.create_window(W, H, "SoftBodySim", None, None)
        glfw.make_context_current(self.window)
        glfw.swap_interval(1)
        imgui.create_context()
        self.gui = GlfwRenderer(self.window, attach_callbacks=False)
        self.cam = Camera(CAMERA)
        self.input = Input(self, self.window, self.gui)

        self.__dict__.update(DEFAULTS)
        self.models = asset_names()
        self.model = "cube" if "cube" in self.models else self.models[0]
        self.paused = False
        self.wire = True
        self.drag_idx = None
        self.drag_target = None
        self.fps = 0.0
        self.step_ms = 0.0
        self.timeout_msg = ""
        self.nsteps = 0
        print("Compiling solvers with numba (first run only)...", flush=True)
        self.build()
        glfw.show_window(self.window)

    def build(self):
        self.sim = SoftBody(self.model)
        m = self.sim.mesh
        # drag handle of each render vertex: the tet vertex with the largest weight
        self.surf_anchor = m.tets[m.surf_tet, np.argmax(m.surf_bary, axis=1)]
        self.drag_idx = None
        self.sim.advance(DT, 0, self.params())  # numba warm-up

    def reset(self):
        """Reset: drop the body again (parameters kept)."""
        self.sim.reset()
        self.drag_idx = None
        self.nsteps = 0
        self.timeout_msg = ""

    def init(self):
        """Init: initial parameters and state."""
        self.__dict__.update(DEFAULTS)
        self.reset()

    def throw(self):
        if not self.sim.exploded:
            self.sim.throw()
            self.paused = False

    def params(self):
        def alpha(key):
            return 0.0 if getattr(self, f"rigid_{key}") else 1.0 / getattr(self, f"k_{key}")
        return dict(iters=self.iters, gravity=self.gravity,
                    mu_s=self.mu_s, mu_k=self.mu_k,
                    alpha_edge=alpha("edge"), alpha_vol=alpha("vol"))

    def do_step(self):
        """One frame step (dt = 1/FPS); paused if it runs longer than STEP_TIMEOUT."""
        if self.sim.exploded:
            return
        h = DT / self.substeps
        drag = None if self.drag_idx is None else (self.drag_idx, self.drag_target, 1.0 / DRAG_K)
        p = self.params()
        t0 = time.perf_counter()
        for s in range(self.substeps):
            self.sim.advance(h, 1, p, drag)
            if self.sim.exploded:
                print(f"Simulation exploded at t = {self.sim.t:.3f} s (h = {h:.3g} s). Press Reset.", flush=True)
                break
            if time.perf_counter() - t0 > STEP_TIMEOUT and s < self.substeps - 1:
                self.paused = True
                self.timeout_msg = (f"timeout (> {STEP_TIMEOUT:g} s): paused at "
                                    f"{s + 1}/{self.substeps}")
                break
        ms = (time.perf_counter() - t0) * 1e3
        self.step_ms = ms if self.step_ms == 0 else 0.9 * self.step_ms + 0.1 * ms
        self.nsteps += 1

    def frame(self):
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
            now = time.perf_counter()
            wait = 1.0 / FPS - (now - last)
            if wait > 0:
                time.sleep(wait)
            now = time.perf_counter()
            dt, last = now - last, now
            self.fps = 1.0 / dt if self.fps == 0 else 0.9 * self.fps + 0.1 / dt
        self.gui.shutdown()
        glfw.terminate()
