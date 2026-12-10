"""OpenGL drawing of the scene (fixed-function pipeline)."""
import numpy as np
from OpenGL.GL import *  # noqa: F401,F403


def gl_init():
    glClearColor(0.12, 0.12, 0.14, 1.0)
    glEnable(GL_LIGHT0)
    glEnable(GL_COLOR_MATERIAL)
    glColorMaterial(GL_FRONT_AND_BACK, GL_AMBIENT_AND_DIFFUSE)
    glLightfv(GL_LIGHT0, GL_AMBIENT, (0.3, 0.3, 0.3, 1))
    glLightfv(GL_LIGHT0, GL_DIFFUSE, (0.8, 0.8, 0.8, 1))
    glShadeModel(GL_FLAT)


def strain_colors(strain, scale=0.02):
    """red = stretched, blue = compressed, saturating at +-scale."""
    s = np.clip(strain / scale, -1, 1)
    if not np.all(np.isfinite(s)):
        s = np.zeros_like(s)
    col = np.empty((len(s), 3), np.float32)
    col[:, 0] = 0.85 + 0.15 * np.maximum(s, 0) - 0.75 * np.maximum(-s, 0)
    col[:, 1] = 0.85 - 0.75 * np.abs(s)
    col[:, 2] = 0.85 + 0.15 * np.maximum(-s, 0) - 0.75 * np.maximum(s, 0)
    return col


def draw(app):
    """Draw support, surface, strain-colored edges, nodes and the drag force of `app`."""
    sim, mesh, is3d = app.sim, app.mesh, app.cam.is3d
    with np.errstate(all="ignore"):
        x = sim.x.astype(np.float32)
    glEnable(GL_DEPTH_TEST)
    glEnableClientState(GL_VERTEX_ARRAY)

    # fixture (wall / ceiling) defined by the scene
    glColor3f(0.35, 0.35, 0.4)
    glBegin(GL_QUADS)
    for quad in app.scene.SUPPORT:
        for v in quad:
            glVertex3f(*v)
    glEnd()

    # filled surface
    faces = mesh.faces
    if not app.wire and len(faces):
        tri = x[faces].reshape(-1, 3)
        glEnable(GL_POLYGON_OFFSET_FILL)
        glPolygonOffset(1.0, 1.0)
        if is3d:
            a, b, c = x[faces[:, 0]], x[faces[:, 1]], x[faces[:, 2]]
            nrm = np.cross(b - a, c - a)
            nrm /= np.linalg.norm(nrm, axis=1, keepdims=True) + 1e-12
            glEnable(GL_LIGHTING)
            glEnableClientState(GL_NORMAL_ARRAY)
            glNormalPointer(GL_FLOAT, 0, np.repeat(nrm, 3, axis=0).astype(np.float32))
            glColor3f(0.55, 0.7, 0.9)
        else:
            glColor3f(0.25, 0.35, 0.5)
        glVertexPointer(3, GL_FLOAT, 0, tri)
        glDrawArrays(GL_TRIANGLES, 0, len(tri))
        glDisableClientState(GL_NORMAL_ARRAY)
        glDisable(GL_LIGHTING)
        glDisable(GL_POLYGON_OFFSET_FILL)

    # edges colored by strain
    seg = x[sim.edges].reshape(-1, 3)
    glEnableClientState(GL_COLOR_ARRAY)
    glColorPointer(3, GL_FLOAT, 0, np.repeat(strain_colors(sim.strain()), 2, axis=0))
    glVertexPointer(3, GL_FLOAT, 0, seg)
    glLineWidth(2.0 if sim.N <= 16 else 1.0)
    glDrawArrays(GL_LINES, 0, len(seg))
    glDisableClientState(GL_COLOR_ARRAY)
    glLineWidth(1.0)

    # few nodes (spring): show the masses as points
    if sim.N <= 16:
        glPointSize(12.0)
        glColor3f(0.6, 0.8, 1.0)
        glVertexPointer(3, GL_FLOAT, 0, x)
        glDrawArrays(GL_POINTS, 0, len(x))

    # fixed nodes
    glPointSize(6.0)
    glColor3f(1.0, 0.8, 0.1)
    fx = x[sim.fixed]
    glVertexPointer(3, GL_FLOAT, 0, fx)
    glDrawArrays(GL_POINTS, 0, len(fx))
    glDisableClientState(GL_VERTEX_ARRAY)

    # drag force: red line particle -> cursor
    if app.drag_idx is not None:
        p = sim.x[app.drag_idx]
        glDisable(GL_DEPTH_TEST)
        glColor3f(1.0, 0.15, 0.15)
        glLineWidth(2.5)
        glBegin(GL_LINES); glVertex3f(*p); glVertex3f(*app.drag_target); glEnd()
        glPointSize(9.0)
        glBegin(GL_POINTS); glVertex3f(*p); glEnd()
        glLineWidth(1.0)
        glEnable(GL_DEPTH_TEST)
