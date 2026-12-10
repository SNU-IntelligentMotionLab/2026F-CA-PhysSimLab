"""Mass-spring model (spring energy 1/2 k (|xj - xi| - L)^2 per edge) and solver dispatch."""
import numpy as np

from physsim.solvers import SOLVERS


class MassSpringSim:
    def __init__(self, mesh):
        self.mesh = mesh
        self.X = mesh.X.copy()
        self.N = len(self.X)
        self.mass = np.asarray(mesh.mass, float)
        self.fixed = np.asarray(mesh.fixed, bool)
        self.w = np.where(self.fixed, 0.0, 1.0 / self.mass)

        e = mesh.edges
        self.edges = e[~(self.fixed[e[:, 0]] & self.fixed[e[:, 1]])]
        self.I, self.J = self.edges[:, 0].copy(), self.edges[:, 1].copy()
        self.L = np.linalg.norm(self.X[self.J] - self.X[self.I], axis=1)
        self.free = (~self.fixed).astype(float)
        self.reset()

    def reset(self):
        self.x = np.array(self.X if self.mesh.X0 is None else self.mesh.X0, float)
        self.v = np.zeros_like(self.x)
        self.drag = None  # (node, target, k_drag)
        self.t = 0.0
        self.exploded = False

    def strain(self):
        l = np.linalg.norm(self.x[self.J] - self.x[self.I], axis=1)
        return (l - self.L) / self.L

    def advance(self, method, h, k, k_pbd, g, iters, count=1):
        """Run `count` substeps of size h."""
        if self.exploded or count <= 0:
            return
        gvec = np.array([0.0, -g, 0.0])
        x0, v0 = self.x.copy(), self.v.copy()
        with np.errstate(all="ignore"):
            SOLVERS[method].advance(self, h, count, k=k, k_pbd=k_pbd, gvec=gvec, iters=iters)
            bad = not np.all(np.isfinite(self.x)) or np.abs(self.x).max() > 1e3
        if bad:
            self.x[:], self.v[:] = x0, v0
            self.exploded = True
            return
        self.t += h * count
