import numpy as np

from physsim.solvers.common import (apply_correction, drag_args, edge_dir, finish_substep, jit,
                                    predict, project_drag, springs)

NAME = "XPBD"


@jit
def _advance(x, v, springs, h, count, alpha, gvec, iters, drag):
    I, J, L, w, free = springs
    for _ in range(count):
        p = predict(x, v, gvec, h, free)
        lam = np.zeros(len(L))
        lam_drag = np.zeros(3)
        for _ in range(iters):
            for e in range(len(L)):
                i, j = I[e], J[e]
                n, l = edge_dir(p, i, j)
                dl = (-(l - L[e]) - alpha * lam[e]) / (w[i] + w[j] + alpha)
                lam[e] += dl
                apply_correction(p, w, i, j, n, dl)
            project_drag(p, w, h, drag, lam_drag)
        finish_substep(x, v, p, h)


def advance(sim, h, count, *, k, gvec, iters, **_):
    alpha = 1.0 / (k * h * h)
    _advance(sim.x, sim.v, springs(sim), h, count, alpha, gvec, iters, drag_args(sim))
