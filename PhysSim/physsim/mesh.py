"""Beam mesh generation.

Springs (edges) connect *every* vertex pair of each grid cell: 2D squares get 4 sides +
both diagonals, 3D cubes get 12 sides + 4 body diagonals (no face diagonals: grid + body
diagonals already fix every strain component, no zero-stiffness mode for n >= 2).
Triangles / Kuhn tetrahedra are kept only for lumped masses and for drawing the surface."""
import itertools
from dataclasses import dataclass

import numpy as np


@dataclass
class Mesh:
    X: np.ndarray                    # (N, 3) rest positions
    edges: np.ndarray                # (E, 2) springs
    faces: np.ndarray                # (F, 3) surface triangles, for drawing
    mass: np.ndarray                 # (N,) lumped masses
    fixed: np.ndarray                # (N,) pinned nodes
    X0: np.ndarray = None            # initial positions (default X)


def _wall_fixed(X):
    return np.isclose(X[:, 0], X[:, 0].min())


def beam_2d(n=5, density=100.0, thickness=0.1):
    """n x 4n squares (beam 2m x 0.5m), left end fixed. Springs: all 6 vertex pairs per square.
    Surface / mass: each square split into 2 triangles."""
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
    edges = _unique_edges(np.array(quads, dtype=np.int64), itertools.combinations(range(4), 2))
    # lumped mass: area / 3 per triangle vertex
    area = 0.5 * h * h
    vol = np.zeros(len(X))
    np.add.at(vol, tris.ravel(), area / 3)
    return Mesh(X, edges, tris.copy(), density * thickness * vol, _wall_fixed(X))


def beam_3d(n=5, density=100.0):
    """n x n x 4n cubes (beam 2m x 0.5m x 0.5m). Springs: 12 cube sides + 4 body diagonals.
    (n = 1 has zero-stiffness modes with this bracing; use n >= 2.)
    Surface / mass: each cube split into 6 tetrahedra (Kuhn / Freudenthal split)."""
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
    edges = _unique_edges(np.array(cubes, dtype=np.int64), pairs)
    faces = _boundary_faces(X, tets)
    v = np.abs(np.einsum('ij,ij->i',
                         np.cross(X[tets[:, 1]] - X[tets[:, 0]], X[tets[:, 2]] - X[tets[:, 0]]),
                         X[tets[:, 3]] - X[tets[:, 0]])) / 6
    vol = np.zeros(len(X))
    for c in range(4):
        np.add.at(vol, tets[:, c], v / 4)
    return Mesh(X, edges, faces, density * vol, _wall_fixed(X))


def _unique_edges(elems, pairs):
    e = np.concatenate([elems[:, [a, b]] for a, b in pairs])
    e.sort(axis=1)
    return np.unique(e, axis=0)


def _boundary_faces(X, tets):
    """Faces used by exactly one tet, oriented outward."""
    count = {}
    for t in tets:
        for opp in range(4):
            f = tuple(t[[q for q in range(4) if q != opp]])
            key = tuple(sorted(f))
            if key in count:
                count[key] = None
            else:
                count[key] = (f, t[opp])
    faces = []
    for v in count.values():
        if v is None:
            continue
        (a, b, c), d = v
        n = np.cross(X[b] - X[a], X[c] - X[a])
        faces.append((a, b, c) if np.dot(n, X[d] - X[a]) < 0 else (a, c, b))
    return np.array(faces, dtype=np.int64)
