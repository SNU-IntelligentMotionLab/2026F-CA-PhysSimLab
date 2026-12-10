"""The ImGui control panel."""
import imgui
import numpy as np

from viewer.config import DT, FPS

LOG = imgui.SLIDER_FLAGS_LOGARITHMIC
SLIDER_W = 150
CHECK_X = 0      # x of the constraint checkboxes, set from the font in draw_panel


def constraint_row(app, key, label):
    """[k slider] label  [on] [rigid]; rigid locks the slider and shows alpha = 0 in it."""
    rigid = getattr(app, f"rigid_{key}")
    if rigid:
        imgui.internal.push_item_flag(imgui.internal.ITEM_DISABLED, True)
        imgui.push_style_var(imgui.STYLE_ALPHA, 0.5)
        imgui.push_style_color(imgui.COLOR_SLIDER_GRAB, 0, 0, 0, 0)
    fmt = "rigid, alpha = 0" if rigid else "%.3g"
    _, k = imgui.slider_float(f"k {label}", getattr(app, f"k_{key}"), 1.0, 1e6, fmt, LOG)
    if rigid:
        imgui.pop_style_color()
        imgui.pop_style_var()
        imgui.internal.pop_item_flag()
    else:
        setattr(app, f"k_{key}", max(k, 1e-3))
    imgui.same_line(CHECK_X)
    _, on = imgui.checkbox(f"on##{key}", getattr(app, f"use_{key}"))
    setattr(app, f"use_{key}", on)
    imgui.same_line()
    _, r = imgui.checkbox(f"rigid##{key}", rigid)
    setattr(app, f"rigid_{key}", r)


def draw_panel(app):
    imgui.new_frame()
    imgui.set_next_window_position(10, 10, imgui.ONCE)
    imgui.begin("SoftBodySim", flags=imgui.WINDOW_ALWAYS_AUTO_RESIZE)
    sim, m = app.sim, app.sim.mesh
    global CHECK_X
    st = imgui.get_style()
    CHECK_X = st.window_padding.x + SLIDER_W + 2 * st.item_inner_spacing.x + imgui.calc_text_size("k volume").x
    imgui.push_item_width(SLIDER_W)

    # info
    imgui.text_colored(f"FPS {app.fps:5.1f}   step {app.step_ms:7.2f} ms", 1.0, 0.85, 0.3)
    imgui.text(f"verts {sim.N}  tets {len(m.tets)}  edges {len(m.edges)}")
    imgui.separator()

    # playback
    if imgui.button("  Play  " if app.paused else " Pause  "):
        app.paused = not app.paused
        app.timeout_msg = ""
    imgui.same_line()
    if app.paused:
        if imgui.button("Step >"):
            app.do_step()
    else:
        imgui.text_disabled("Step >")
    imgui.same_line()
    if imgui.button("Reset"):
        app.reset()
    imgui.same_line()
    if imgui.button("Init"):
        app.init()
    imgui.same_line()
    imgui.push_style_color(imgui.COLOR_BUTTON, 0.70, 0.18, 0.18)
    imgui.push_style_color(imgui.COLOR_BUTTON_HOVERED, 0.85, 0.25, 0.25)
    imgui.push_style_color(imgui.COLOR_BUTTON_ACTIVE, 0.95, 0.35, 0.30)
    if imgui.button("Throw!"):
        app.throw()
    imgui.pop_style_color(3)
    imgui.text(f"t {sim.t:.4f} s   step {app.nsteps}")
    imgui.separator()

    # model
    changed, i = imgui.combo("model", app.models.index(app.model), app.models)
    if changed and app.models[i] != app.model:
        app.model = app.models[i]
        app.build()

    # parameters
    imgui.text_disabled(f"dt 1/{FPS} s   h {DT / max(1, app.substeps) * 1e3:.3f} ms")
    _, app.substeps = imgui.slider_int("substeps", app.substeps, 1, 100)
    _, app.iters = imgui.slider_int("iterations", app.iters, 1, 50)
    app.substeps, app.iters = max(1, app.substeps), max(1, app.iters)

    imgui.text("constraints  (k = 1/alpha)")
    constraint_row(app, "edge", "edge")
    constraint_row(app, "vol", "volume")

    _, app.gravity = imgui.slider_float("gravity [m/s^2]", app.gravity, 0.0, 30.0, "%.2f")
    _, app.wire = imgui.checkbox("wireframe", app.wire)
    imgui.separator()

    # status
    if app.timeout_msg:
        imgui.text_colored(app.timeout_msg, 1.0, 0.6, 0.2)
    if sim.exploded:
        imgui.text_colored("UNSTABLE - press Reset", 1.0, 0.35, 0.35)
    if app.drag_idx is not None:
        d = np.linalg.norm(app.drag_target - sim.x[app.drag_idx])
        imgui.text_colored(f"drag {app.drag_idx}: |d| = {d:.3f} m", 1.0, 0.4, 0.4)
    imgui.text_disabled("Esc quit")
    imgui.text_disabled("L-drag vertex pull, empty orbit")
    imgui.text_disabled("R-drag pan, wheel zoom")
    imgui.pop_item_width()
    imgui.end()
    imgui.render()
