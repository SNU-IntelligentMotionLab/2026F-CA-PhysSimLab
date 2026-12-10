import numpy as np

from physsim.solvers.common import (apply_correction, drag_args, edge_dir, finish_substep, jit,
                                    predict, project_drag, springs)

NAME = "PBD"


@jit
def _advance(x, v, springs, h, count, k_pbd, gvec, iters, drag):
    I, J, L, w, free = springs
    for _ in range(count):
        p = predict(x, v, gvec, h, free)
        lam_drag = np.zeros(3)
        for _ in range(iters):
            for e in range(len(L)):
                i, j = I[e], J[e]
                n, l = edge_dir(p, i, j)
                apply_correction(p, w, i, j, n, k_pbd * -(l - L[e]) / (w[i] + w[j]))
            project_drag(p, w, h, drag, lam_drag)
        finish_substep(x, v, p, h)


def advance(sim, h, count, *, k_pbd, gvec, iters, **_):
    # Müller et al. 2007: k' = 1 - (1 - k)^(1/n) so that n iterations remove the fraction k of the error
    k_iter = 1.0 - (1.0 - k_pbd) ** (1.0 / iters)
    _advance(sim.x, sim.v, springs(sim), h, count, k_iter, gvec, iters, drag_args(sim))
