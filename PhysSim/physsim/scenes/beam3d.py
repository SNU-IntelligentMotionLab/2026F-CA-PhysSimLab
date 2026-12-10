"""3D cantilever: n x n x 4n cubes, each split into 6 Kuhn tetrahedra; x = 0 face fixed."""
import itertools

import numpy as np

from physsim.scenes.mesh import Mesh, boundary_faces, unique_edges, wall_fixed

NAME = "3D beam"
VIEW = "3d"
DEFAULTS = {}
SUBSTEPS = {0: 1000, 1: 100}  # Explicit Euler, RK4
K_RANGE = (5000.0, 1e7)
KPBD_RANGE = (0.5, 1.0)
KPBD_LOG = False
CAMERA = dict(target=(0.9, -0.3, 0.0), yaw=35.0, pitch=20.0, dist=4.2)
SUPPORT = [np.array([(-0.01, -0.45, -0.45), (-0.01, 0.45, -0.45),
                     (-0.01, 0.45, 0.45), (-0.01, -0.45, 0.45)])]
DENSITY = 100.0  # [kg/m^3]


def build(n):
    """Springs: 12 cube sides + 4 body diagonals (no face diagonals needed; n >= 2 has no
    zero-stiffness mode). Surface / mass: each cube split into 6 Kuhn tetrahedra."""
    nx, ny, nz, h = 4 * n, n, n, 0.5 / n
    idx = lambda i, j, k: i + (nx + 1) * (j + (ny + 1) * k)
    X = np.array([[i * h, j * h - ny * h / 2, k * h - nz * h / 2]
                  for k in range(nz + 1) for j in range(ny + 1) for i in range(nx + 1)])
    tet_list, cubes = [], []
    for k in range(nz):
        for j in range(ny):
            for i in range(nx):
                cubes.append([idx(i + a, j + b, k + c)
                              for a in (0, 1) for b in (0, 1) for c in (0, 1)])
                for perm in itertools.permutations(range(3)):
                    p = [0, 0, 0]
                    tet = [idx(i, j, k)]
                    for ax in perm:  # walk 000 -> 111 along the axes in perm order
                        p[ax] = 1
                        tet.append(idx(i + p[0], j + p[1], k + p[2]))
                    tet_list.append(tet)
    tets = np.array(tet_list, dtype=np.int64)
    # corner q = 4a + 2b + c for offsets (a, b, c): sides differ in 1 bit, body diagonals in 3
    pairs = [(p, q) for p, q in itertools.combinations(range(8), 2) if bin(p ^ q).count("1") in (1, 3)]
    edges = unique_edges(np.array(cubes, dtype=np.int64), pairs)
    faces = boundary_faces(X, tets)
    v = np.abs(np.einsum('ij,ij->i',
                         np.cross(X[tets[:, 1]] - X[tets[:, 0]], X[tets[:, 2]] - X[tets[:, 0]]),
                         X[tets[:, 3]] - X[tets[:, 0]])) / 6
    vol = np.zeros(len(X))
    for c in range(4):
        np.add.at(vol, tets[:, c], v / 4)
    return Mesh(X, edges, faces, DENSITY * vol, wall_fixed(X))
