"""Tet meshes loaded from assets/<name>.obj: tets (Kuhn-split voxel cages) + a textured render mesh.

Asset obj: standard OBJ plus one custom tag.
    v x y z          vertices [m]: the tet vertices, then the render-mesh vertices
    t a b c d        tetrahedron (1-based v indices); edges are derived from these at load
    vt u v / f v/vt  textured render mesh (mtllib -> map_Kd is the texture)
Each render vertex is embedded in the tet containing it (barycentric weights computed at load;
a render vertex that is a tet vertex gets weight 1), so it follows the simulated tets (cage).
"""
from dataclasses import dataclass
from pathlib import Path

import numpy as np

ASSETS = Path(__file__).resolve().parents[1] / "assets"


@dataclass
class TetMesh:
    X: np.ndarray          # (N, 3) rest positions
    tets: np.ndarray       # (T, 4) positively oriented
    edges: np.ndarray      # (E, 2) unique tet edges
    mass: np.ndarray       # (N,) lumped masses
    surf_tris: np.ndarray  # (S, 3) render triangles
    surf_uv: np.ndarray    # (R, 2)
    surf_tet: np.ndarray   # (R,)
    surf_bary: np.ndarray  # (R, 4)
    texture: Path

    def embed(self, x):
        """Render-vertex positions for tet-vertex positions x."""
        return np.einsum("rk,rkj->rj", self.surf_bary, x[self.tets[self.surf_tet]])


def tet_volumes(X, tets):
    a, b, c, d = (X[tets[:, k]] for k in range(4))
    return np.einsum("ij,ij->i", b - a, np.cross(c - a, d - a)) / 6.0


def orient(X, tets):
    tets = tets.copy()
    neg = tet_volumes(X, tets) < 0
    tets[neg] = tets[neg][:, [0, 2, 1, 3]]
    return tets


def tet_edges(tets):
    pairs = tets[:, [[0, 1], [0, 2], [0, 3], [1, 2], [1, 3], [2, 3]]].reshape(-1, 2)
    return np.unique(np.sort(pairs, axis=1), axis=0)


def read_obj(path):
    """-> V, T, F (S, 3, 2) of (v, vt), tets, texture (map_Kd of the mtllib, one material)."""
    path = Path(path)
    V, T, F, tets, tex = [], [], [], [], None
    for line in open(path):
        w = line.split()
        if not w:
            continue
        if w[0] == "v":
            V.append([float(c) for c in w[1:4]])
        elif w[0] == "vt":
            T.append([float(c) for c in w[1:3]])
        elif w[0] == "t":
            tets.append([int(c) - 1 for c in w[1:5]])
        elif w[0] == "f":
            c = [p.split("/") for p in w[1:]]
            for j in range(1, len(c) - 1):
                F.append([[int(c[i][0]) - 1, int(c[i][1]) - 1] for i in (0, j, j + 1)])
        elif w[0] == "mtllib":
            for l2 in open(path.parent / w[1]):
                q = l2.split(None, 1)
                if q and q[0] == "map_Kd":
                    tex = (path.parent / q[1].strip()).resolve()
    return (np.array(V, float), np.array(T, float).reshape(-1, 2),
            np.array(F, np.int64).reshape(-1, 3, 2), np.array(tets, np.int64).reshape(-1, 4), tex)


def _bary(Minv, x0, P, cand):
    """Barycentric weights of points P (n,3) in candidate tets cand (n,k)."""
    w = np.einsum("nkij,nkj->nki", Minv[cand], P[:, None] - x0[cand])
    return np.concatenate([1 - w.sum(-1, keepdims=True), w], axis=-1)


def locate(X, tets, P):
    """For each point: the tet whose barycentric weights are least negative, and the weights.
    Tets are binned on a uniform grid by their bounding boxes; a point only tests its bin's tets
    (brute force for points outside every candidate)."""
    x0 = X[tets[:, 0]]
    Minv = np.linalg.inv(np.stack([X[tets[:, k]] - x0 for k in (1, 2, 3)], axis=-1))
    lo, hi = X[tets].min(1), X[tets].max(1)
    cs = np.median((hi - lo).max(1))
    org = X.min(0)
    dims = np.floor((X.max(0) - org) / cs).astype(int) + 1
    b0 = np.floor((lo - org) / cs).astype(int)
    b1 = np.minimum(np.floor((hi - org) / cs).astype(int), dims - 1)
    span = (b1 - b0).max() + 1
    pairs = []
    for d in np.ndindex(span, span, span):
        b = b0 + d
        m = (b <= b1).all(1)
        pairs.append(np.c_[np.ravel_multi_index(b[m].T, dims), np.nonzero(m)[0]])
    pairs = np.concatenate(pairs)
    pairs = pairs[np.argsort(pairs[:, 0], kind="stable")]
    start = np.searchsorted(pairs[:, 0], np.arange(np.prod(dims) + 1))
    cnt = np.diff(start)
    table = np.full((len(cnt), max(cnt.max(), 1)), -1)
    col = np.arange(len(pairs)) - start[pairs[:, 0]]
    table[pairs[:, 0], col] = pairs[:, 1]

    pb = np.clip(np.floor((P - org) / cs).astype(int), 0, dims - 1)
    cand = table[np.ravel_multi_index(pb.T, dims)]
    W = _bary(Minv, x0, P, np.maximum(cand, 0))
    score = np.where(cand >= 0, W.min(-1), -np.inf)
    best = np.argmax(score, axis=1)
    r = np.arange(len(P))
    tet, bary = cand[r, best], W[r, best]
    miss = score[r, best] < -1e-6
    for s in range(0, int(miss.sum()), 256):  # outside the candidates: test all tets
        idx = np.nonzero(miss)[0][s:s + 256]
        Wm = _bary(Minv, x0, P[idx], np.broadcast_to(np.arange(len(tets)), (len(idx), len(tets))))
        bm = np.argmax(Wm.min(-1), axis=1)
        tet[idx], bary[idx] = bm, Wm[np.arange(len(idx)), bm]
    return tet, bary


def load(name, density=100.0):
    V, T, F, tets, tex = read_obj(ASSETS / f"{name}.obj")
    tets = orient(V, tets)
    N = tets.max() + 1  # tet vertices come first
    X = V[:N]
    edges = tet_edges(tets)
    mass = np.zeros(N)
    np.add.at(mass, tets.ravel(), np.repeat(density * tet_volumes(X, tets) / 4, 4))

    pairs, stris = np.unique(F.reshape(-1, 2), axis=0, return_inverse=True)  # render vertices
    vi = pairs[:, 0]
    tet, bary = np.empty(len(vi), np.int64), np.zeros((len(vi), 4))
    own = vi < N  # tet vertex: one-hot weights in any tet that uses it
    first = np.full(N, -1)
    first[tets.ravel()[::-1]] = np.repeat(np.arange(len(tets)), 4)[::-1]
    tet[own] = first[vi[own]]
    bary[own] = tets[tet[own]] == vi[own, None]
    tet[~own], bary[~own] = locate(X, tets, V[vi[~own]])
    return TetMesh(X, tets, edges, mass, stris.reshape(-1, 3),
                   T[pairs[:, 1]].astype(np.float32), tet, bary, tex)


def asset_names():
    return sorted(p.stem for p in ASSETS.glob("*.obj"))
