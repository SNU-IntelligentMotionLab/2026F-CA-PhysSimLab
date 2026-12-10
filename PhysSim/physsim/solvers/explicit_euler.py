
from physsim.solvers.common import accel, drag_args, jit, springs

NAME = "Explicit Euler"


@jit
def _advance(x, v, springs, h, count, k, gvec, drag):
    for _ in range(count):
        a = accel(x, v, springs, k, gvec, drag)
        x[:] = x + h * v
        v[:] = v + h * a


def advance(sim, h, count, *, k, gvec, **_):
    _advance(sim.x, sim.v, springs(sim), h, count, k, gvec, drag_args(sim))
