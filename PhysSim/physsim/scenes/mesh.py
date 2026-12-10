"""Mesh container and helpers shared by the scenes."""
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


def wall_fixed(X):
    return np.isclose(X[:, 0], X[:, 0].min())


def unique_edges(elems, pairs):
    e = np.concatenate([elems[:, [a, b]] for a, b in pairs])
    e.sort(axis=1)
    return np.unique(e, axis=0)


def boundary_faces(X, tets):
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
