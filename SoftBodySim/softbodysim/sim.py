"""Soft body state + XPBD stepping (kernels in solver.py)."""
import numpy as np

from softbodysim import solver
from softbodysim.config import WALLS
from softbodysim.mesh import load, tet_volumes


def rotation(rx, ry, rz):
    """Rotation matrix from angles in degrees (X, then Y, then Z)."""
    a, b, c = np.radians([rx, ry, rz])
    Rx = np.array([[1, 0, 0], [0, np.cos(a), -np.sin(a)], [0, np.sin(a), np.cos(a)]])
    Ry = np.array([[np.cos(b), 0, np.sin(b)], [0, 1, 0], [-np.sin(b), 0, np.cos(b)]])
    Rz = np.array([[np.cos(c), -np.sin(c), 0], [np.sin(c), np.cos(c), 0], [0, 0, 1]])
    return Rz @ Ry @ Rx


class SoftBody:
    def __init__(self, asset="cube", density=100.0):
        self.mesh = m = load(asset, density)
        self.N = len(m.X)
        self.w = 1.0 / m.mass
        self.L = np.linalg.norm(m.X[m.edges[:, 0]] - m.X[m.edges[:, 1]], axis=1)
        self.V0 = tet_volumes(m.X, m.tets)
        self.lam_e = np.zeros(len(m.edges))
        self.lam_v = np.zeros(len(m.tets))
        self.xprev = np.zeros((self.N, 3))
        self.reset()

    def reset(self, clearance=0.7, rot=(25.0, 0.0, 20.0)):
        X = self.mesh.X - self.mesh.X.mean(axis=0)
        self.x = X @ rotation(*rot).T
        self.x[:, 1] += clearance - self.x[:, 1].min()
        self.v = np.zeros((self.N, 3))
        self.t = 0.0
        self.exploded = False

    def throw(self, rng=np.random):
        """Random linear velocity (mostly upward) plus a random spin about the centroid."""
        c = self.x.mean(axis=0)
        lin = rng.uniform([-3, 4, -3], [3, 7, 3])
        omega = rng.uniform(-6, 6, 3)
        self.v += lin + np.cross(omega, self.x - c)

    def advance(self, h, count, p, drag=None):
        """p: dict with iters, gravity, mu_s, mu_k, and
        alpha_edge / alpha_vol (0 = rigid)."""
        B = WALLS
        planes = np.array([[0, 1, 0, 0.0],
                           [1, 0, 0, -B], [-1, 0, 0, -B],
                           [0, 0, 1, -B], [0, 0, -1, -B]], float)
        di, dt, ad = (-1, np.zeros(3), 0.0) if drag is None else (drag[0], np.asarray(drag[1], float), drag[2])
        m = self.mesh
        x0, v0 = self.x.copy(), self.v.copy()
        with np.errstate(all="ignore"):
            solver.advance(
                self.x, self.v, self.w, self.xprev, m.edges, self.L, self.lam_e,
                m.tets, self.V0, self.lam_v, float(p["alpha_edge"]), float(p["alpha_vol"]),
                np.array([0.0, -p["gravity"], 0.0]), planes, p["mu_s"], p["mu_k"],
                int(di), dt, float(ad), h, int(p["iters"]), int(count))
            bad = not np.all(np.isfinite(self.x)) or np.abs(self.x).max() > 1e3
        if bad:
            self.x[:], self.v[:] = x0, v0
            self.exploded = True
            return
        self.t += h * count
