"""glfw input: imgui first, then Esc, vertex dragging and camera control."""
import glfw
import imgui
import numpy as np


class Input:
    def __init__(self, app, window, renderer):
        self.app, self.win, self.r = app, window, renderer
        self.io = imgui.get_io()
        self.last = glfw.get_cursor_pos(window)
        self.drag_depth = 0.0
        glfw.set_key_callback(window, self.on_key)
        glfw.set_char_callback(window, renderer.char_callback)
        glfw.set_window_size_callback(window, renderer.resize_callback)
        glfw.set_cursor_pos_callback(window, self.on_cursor)
        glfw.set_mouse_button_callback(window, self.on_button)
        glfw.set_scroll_callback(window, self.on_scroll)

    def on_key(self, win, key, scancode, action, mods):
        self.r.keyboard_callback(win, key, scancode, action, mods)
        if action != glfw.PRESS or self.io.want_capture_keyboard:
            return
        if key == glfw.KEY_ESCAPE:
            glfw.set_window_should_close(win, True)

    def on_button(self, win, button, action, mods):
        if button == glfw.MOUSE_BUTTON_LEFT and action == glfw.RELEASE:
            self.app.drag_idx = None
        if self.io.want_capture_mouse:
            return
        if button == glfw.MOUSE_BUTTON_LEFT and action == glfw.PRESS:
            self.pick(*glfw.get_cursor_pos(win))

    def on_cursor(self, win, mx, my):
        dx, dy = mx - self.last[0], my - self.last[1]
        self.last = (mx, my)
        app = self.app
        if app.drag_idx is not None:
            app.drag_target = app.cam.unproject(mx, my, self.drag_depth)
            return
        if self.io.want_capture_mouse:
            return
        if glfw.get_mouse_button(win, glfw.MOUSE_BUTTON_LEFT) == glfw.PRESS:
            app.cam.orbit(dx, dy)
        elif glfw.get_mouse_button(win, glfw.MOUSE_BUTTON_RIGHT) == glfw.PRESS:
            app.cam.pan(dx, dy)

    def on_scroll(self, win, xoff, yoff):
        self.r.scroll_callback(win, xoff, yoff)
        if not self.io.want_capture_mouse:
            self.app.cam.zoom(yoff)

    def pick(self, mx, my, radius=18.0):
        """Grab the front-most surface vertex within `radius` px of the cursor (drags its tet vertex)."""
        app = self.app
        if app.sim.exploded:
            return
        win, depth = app.cam.project(app.sim.mesh.embed(app.sim.x))
        d = np.hypot(win[:, 0] - mx, win[:, 1] - my)
        near = np.nonzero(d < radius)[0]
        if len(near) == 0:
            return
        k = near[np.argmin(depth[near] + 1e-4 * d[near])]
        app.drag_idx = int(app.surf_anchor[k])
        self.drag_depth = depth[k]
        app.drag_target = app.cam.unproject(mx, my, self.drag_depth)
