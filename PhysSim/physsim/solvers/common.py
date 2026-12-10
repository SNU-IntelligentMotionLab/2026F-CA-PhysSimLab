"""Pieces shared by the solvers (numba).
3-vectors are tuples (x, y, z): numba keeps them in registers, no allocation."""
import numba as nb
import numpy as np

jit = nb.njit(cache=True)


def springs(sim):
    """(I, J, L, w, free): edges i-j, rest lengths, inverse masses, 1 = not fixed."""
    return sim.I, sim.J, sim.L, sim.w, sim.free


def drag_args(sim):
    """(node, target, k_drag); node -1 = no drag."""
    if sim.drag is None:
        return -1, np.zeros(3), 0.0
    i, target, kd = sim.drag
    return int(i), np.asarray(target, float), float(kd)


# 3-vectors
@jit
def vec(a, i):
    return (a[i, 0], a[i, 1], a[i, 2])


@jit
def sub(a, b):
    return (a[0] - b[0], a[1] - b[1], a[2] - b[2])


@jit
def mul(a, s):
    return (a[0] * s, a[1] * s, a[2] * s)


@jit
def dot(a, b):
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


@jit
def axpy(x, i, s, u):
    """x[i] += s * u"""
    x[i, 0] += s * u[0]
    x[i, 1] += s * u[1]
    x[i, 2] += s * u[2]


# springs
@jit
def edge_dir(p, i, j):
    """Unit direction n = (p_j - p_i) / l and length l."""
    d = sub(vec(p, j), vec(p, i))
    l = np.sqrt(dot(d, d))
    return mul(d, 1.0 / l), l


@jit
def apply_correction(p, w, i, j, n, dl):
    """p_i -= w_i n dl,  p_j += w_j n dl"""
    axpy(p, i, -w[i] * dl, n)
    axpy(p, j, w[j] * dl, n)


@jit
def accel(x, v, springs, k, gvec, drag):
    """Springs + mouse drag + gravity."""
    I, J, L, w, free = springs
    F = np.zeros_like(x)
    for e in range(len(L)):
        i, j = I[e], J[e]
        n, l = edge_dir(x, i, j)
        fs = k * (l - L[e])
        axpy(F, i, fs, n)
        axpy(F, j, -fs, n)
    di, target, kd = drag
    if di >= 0:
        F[di] += kd * (target - x[di])
    return (F * w.reshape(-1, 1) + gvec) * free.reshape(-1, 1)


# position based (PBD / XPBD)
@jit
def predict(x, v, gvec, h, free):
    """p = x + h (v + h g), no gravity on fixed nodes."""
    return x + h * (v + h * np.outer(free, gvec))


@jit
def project_drag(p, w, h, drag, lam):
    """Mouse spring as a compliant constraint C = p_i - target (compliance 1/k_drag)."""
    di, target, kd = drag
    if di < 0 or w[di] == 0 or kd <= 0:
        return
    a_d = 1.0 / (kd * h * h)
    dl = (-(p[di] - target) - a_d * lam) / (w[di] + a_d)
    lam += dl
    p[di] += w[di] * dl


@jit
def finish_substep(x, v, p, h):
    """v = (p - x)/h, x = p."""
    v[:] = (p - x) / h
    x[:] = p
