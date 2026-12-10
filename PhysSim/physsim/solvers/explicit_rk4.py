
from physsim.solvers.common import accel, drag_args, jit, springs

NAME = "Explicit RK4"


@jit
def _advance(x, v, springs, h, count, k, gvec, drag):
    for _ in range(count):
        a1 = accel(x, v, springs, k, gvec, drag)
        x2, v2 = x + 0.5 * h * v, v + 0.5 * h * a1
        a2 = accel(x2, v2, springs, k, gvec, drag)
        x3, v3 = x + 0.5 * h * v2, v + 0.5 * h * a2
        a3 = accel(x3, v3, springs, k, gvec, drag)
        x4, v4 = x + h * v3, v + h * a3
        a4 = accel(x4, v4, springs, k, gvec, drag)
        x[:] = x + h / 6 * (v + 2 * v2 + 2 * v3 + v4)
        v[:] = v + h / 6 * (a1 + 2 * a2 + 2 * a3 + a4)


def advance(sim, h, count, *, k, gvec, **_):
    _advance(sim.x, sim.v, springs(sim), h, count, k, gvec, drag_args(sim))
