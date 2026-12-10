"""Fixed-function OpenGL drawing: checkered floor (its edges are the walls), textured soft body, drag line."""
import numpy as np
from OpenGL.GL import *  # noqa: F401,F403

from softbodysim.config import WALLS


def gl_init():
    glClearColor(0.12, 0.12, 0.14, 1.0)
    glEnable(GL_LIGHT0)
    glEnable(GL_COLOR_MATERIAL)
    glColorMaterial(GL_FRONT_AND_BACK, GL_AMBIENT_AND_DIFFUSE)
    glLightfv(GL_LIGHT0, GL_AMBIENT, (0.35, 0.35, 0.35, 1))
    glLightfv(GL_LIGHT0, GL_DIFFUSE, (0.75, 0.75, 0.75, 1))
    glShadeModel(GL_FLAT)
    glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA)


_textures = {}


def texture(path):
    """GL texture for an image file (cached; v = 0 at the bottom row as in OBJ)."""
    if path not in _textures:
        from PIL import Image
        img = Image.open(path).convert("RGB").transpose(Image.FLIP_TOP_BOTTOM)
        tid = glGenTextures(1)
        glBindTexture(GL_TEXTURE_2D, tid)
        glPixelStorei(GL_UNPACK_ALIGNMENT, 1)
        glTexImage2D(GL_TEXTURE_2D, 0, GL_RGB, *img.size, 0, GL_RGB, GL_UNSIGNED_BYTE, img.tobytes())
        glGenerateMipmap(GL_TEXTURE_2D)
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR_MIPMAP_LINEAR)
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR)
        _textures[path] = tid
    return _textures[path]


def vertex_normals(P, tris):
    n = np.cross(P[tris[:, 1]] - P[tris[:, 0]], P[tris[:, 2]] - P[tris[:, 0]])  # area weighted
    N = np.zeros_like(P)
    for k in range(3):
        for c in range(3):
            N[:, c] += np.bincount(tris[:, k], n[:, c], len(P))
    return N / (np.linalg.norm(N, axis=1, keepdims=True) + 1e-12)


def draw_floor(extent=WALLS, cell=0.5):
    glDisable(GL_LIGHTING)
    glBegin(GL_QUADS)
    k = int(extent / cell)
    for i in range(-k, k):
        for j in range(-k, k):
            c = 0.30 if (i + j) % 2 == 0 else 0.24
            glColor3f(c, c, c + 0.02)
            x0, z0 = i * cell, j * cell
            glVertex3f(x0, 0, z0); glVertex3f(x0, 0, z0 + cell)
            glVertex3f(x0 + cell, 0, z0 + cell); glVertex3f(x0 + cell, 0, z0)
    glEnd()


def draw(app):
    sim, m = app.sim, app.sim.mesh
    glEnable(GL_DEPTH_TEST)
    draw_floor()
    with np.errstate(all="ignore"):
        x = sim.x.astype(np.float32)
    glEnableClientState(GL_VERTEX_ARRAY)

    # textured render surface embedded in the tets
    P = m.embed(sim.x)
    glEnable(GL_LIGHTING)
    glShadeModel(GL_SMOOTH)
    glEnable(GL_TEXTURE_2D)
    glColor3f(1, 1, 1)
    glEnableClientState(GL_NORMAL_ARRAY)
    glEnableClientState(GL_TEXTURE_COORD_ARRAY)
    glVertexPointer(3, GL_FLOAT, 0, P.astype(np.float32))
    glNormalPointer(GL_FLOAT, 0, vertex_normals(P, m.surf_tris).astype(np.float32))
    glTexCoordPointer(2, GL_FLOAT, 0, m.surf_uv)
    idx = m.surf_tris.astype(np.uint32).ravel()
    glBindTexture(GL_TEXTURE_2D, texture(m.texture))
    glDrawElements(GL_TRIANGLES, len(idx), GL_UNSIGNED_INT, idx)
    glDisableClientState(GL_TEXTURE_COORD_ARRAY)
    glDisableClientState(GL_NORMAL_ARRAY)
    glDisable(GL_TEXTURE_2D)
    glShadeModel(GL_FLAT)
    glDisable(GL_LIGHTING)
    if app.wire:  # simulated tet edges (the cage) over the surface
        seg = x[m.edges].reshape(-1, 3)
        glEnable(GL_BLEND)
        glColor4f(0.55, 0.8, 1.0, 0.7)
        glVertexPointer(3, GL_FLOAT, 0, seg)
        glDrawArrays(GL_LINES, 0, len(seg))
        glDisable(GL_BLEND)
    glDisableClientState(GL_VERTEX_ARRAY)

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

