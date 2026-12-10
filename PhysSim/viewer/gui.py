"""The ImGui control panel."""
import imgui
import numpy as np

from physsim import METHODS, SCENES
from viewer.config import DRAG_K, DT, FPS

LOG = imgui.SLIDER_FLAGS_LOGARITHMIC
SLIDER_W = 150


def begin_disabled(on):
    """Grey out and lock the next widget; its format string shows why."""
    if on:
        imgui.internal.push_item_flag(imgui.internal.ITEM_DISABLED, True)
        imgui.push_style_var(imgui.STYLE_ALPHA, 0.5)
        imgui.push_style_color(imgui.COLOR_SLIDER_GRAB, 0, 0, 0, 0)


def end_disabled(on):
    if on:
        imgui.pop_style_color()
        imgui.pop_style_var()
        imgui.internal.pop_item_flag()


def draw_panel(app):
    imgui.new_frame()
    imgui.set_next_window_position(10, 10, imgui.ONCE)
    imgui.begin("PhysSim", flags=imgui.WINDOW_ALWAYS_AUTO_RESIZE)
    sim = app.sim
    imgui.push_item_width(SLIDER_W)

    # info
    imgui.text_colored(f"FPS {app.fps:5.1f}   step {app.step_ms:7.2f} ms", 1.0, 0.85, 0.3)
    imgui.text(f"particles {sim.N}  springs {len(sim.edges)}")
    imgui.separator()

    # playback
    if imgui.button("  Play  " if app.paused else " Pause  "):
        app.paused = not app.paused
        app.timeout_msg = ""
    imgui.same_line()
    if app.paused:
        if imgui.button("Step >"):
            app.do_step()
        imgui.same_line()
        if imgui.button("Substep >"):
            app.do_substep()
    else:
        imgui.text_disabled("Step >")
        imgui.same_line()
        imgui.text_disabled("Substep >")
    imgui.same_line()
    if imgui.button("Reset"):
        app.reset()
    imgui.same_line()
    if imgui.button("Init"):
        app.init()
    imgui.text(f"t {sim.t:.4f} s   step {app.nsteps}   sub {app.sub_idx}/{app.substeps}")
    imgui.separator()

    # scene / method
    keys = list(SCENES)
    changed, i = imgui.combo("scene", keys.index(app.scene_key), [SCENES[k].NAME for k in keys])
    if changed and keys[i] != app.scene_key:
        app.set_scene(keys[i])
    changed, m = imgui.combo("method", app.method, METHODS)
    if changed and m != app.method:
        app.set_method(m)

    # parameters
    imgui.text_disabled(f"dt 1/{FPS} s   h {DT / max(1, app.substeps) * 1e3:.3f} ms")
    _, app.substeps = imgui.slider_int("substeps", app.substeps, 1, 5000, "%d", LOG)
    off = app.method < 2
    begin_disabled(off)
    _, it = imgui.slider_int("iterations", app.iters, 1, 50, "(X)PBD only" if off else "%d")
    end_disabled(off)
    if not off:
        app.iters = it
    app.substeps, app.iters = max(1, app.substeps), max(1, app.iters)
    if app.method == 2:
        lo, hi = app.scene.KPBD_RANGE
        _, app.k_pbd = imgui.slider_float("k_pbd", app.k_pbd, lo, hi, "%.3g",
                                          LOG if app.scene.KPBD_LOG else 0)
        app.k_pbd = min(max(app.k_pbd, 0.0), 1.0)
    else:
        rigid = app.method == 3 and app.rigid
        begin_disabled(rigid)
        _, k = imgui.slider_float("k [N/m]", app.k, *app.scene.K_RANGE,
                                  "rigid, alpha = 0" if rigid else "%.4g", LOG)
        end_disabled(rigid)
        if not rigid:
            app.k = max(k, 1e-3)
        if app.method == 3:
            imgui.same_line()
            _, app.rigid = imgui.checkbox("rigid", app.rigid)
    _, app.gravity = imgui.slider_float("gravity [m/s^2]", app.gravity, 0.0, 50.0, "%.2f")
    _, app.wire = imgui.checkbox("wireframe", app.wire)
    imgui.separator()

    # status
    if app.timeout_msg:
        imgui.text_colored(app.timeout_msg, 1.0, 0.6, 0.2)
    if sim.exploded:
        imgui.text_colored("UNSTABLE - press Reset", 1.0, 0.35, 0.35)
    if app.drag_idx is not None:
        f = DRAG_K * np.linalg.norm(app.drag_target - sim.x[app.drag_idx])
        imgui.text_colored(f"drag {app.drag_idx}: |F| = {f:.3f} N", 1.0, 0.4, 0.4)
    imgui.text_disabled("Esc quit")
    imgui.text_disabled("L-drag particle pull, empty orbit (3D)")
    imgui.text_disabled("R-drag pan, wheel zoom")
    imgui.pop_item_width()
    imgui.end()
    imgui.render()
