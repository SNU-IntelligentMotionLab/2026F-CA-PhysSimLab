"""2D cantilever: n x 4n quads, each split into 2 triangles; left end fixed."""
import itertools

import numpy as np

from physsim.scenes.mesh import Mesh, unique_edges, wall_fixed

NAME = "2D beam"
VIEW = "2d"
DEFAULTS = {}
SUBSTEPS = {0: 1000, 1: 100}  # Explicit Euler, RK4
K_RANGE = (5000.0, 1e7)
KPBD_RANGE = (0.5, 1.0)
KPBD_LOG = False
CAMERA = dict(target=(0.45, -0.2, 0.0), yaw=0.0, pitch=0.0, dist=3.5)
SUPPORT = [np.array([(-0.06, -0.45, 0), (-0.01, -0.45, 0), (-0.01, 0.45, 0), (-0.06, 0.45, 0)])]
THICKNESS = 0.1  # out-of-plane thickness [m]
DENSITY = 100.0  # [kg/m^3]


def build(n):
    """Springs: all 6 vertex pairs per square. Surface / mass: each square split into 2 triangles."""
    nx, ny, h = 4 * n, n, 0.5 / n
    idx = lambda i, j: i + (nx + 1) * j
    X = np.array([[i * h, j * h - ny * h / 2, 0.0]
                  for j in range(ny + 1) for i in range(nx + 1)])
    tri_list, quads = [], []
    for j in range(ny):
        for i in range(nx):
            a, b, c, d = idx(i, j), idx(i + 1, j), idx(i + 1, j + 1), idx(i, j + 1)
            tri_list += [(a, b, c), (a, c, d)]
            quads.append((a, b, c, d))
    tris = np.array(tri_list, dtype=np.int64)
    edges = unique_edges(np.array(quads, dtype=np.int64), itertools.combinations(range(4), 2))
    # lumped mass: area / 3 per triangle vertex
    area = 0.5 * h * h
    vol = np.zeros(len(X))
    np.add.at(vol, tris.ravel(), area / 3)
    return Mesh(X, edges, tris.copy(), DENSITY * THICKNESS * vol, wall_fixed(X))
