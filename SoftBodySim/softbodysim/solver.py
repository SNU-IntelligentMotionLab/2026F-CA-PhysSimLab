"""XPBD kernels (numba).
Every constraint is normalized by its rest value (C = l/L - 1, V/V0 - 1), so one compliance
scale fits both types.

General XPBD update for a constraint C with gradients g_k and compliance alpha:
    alpha~ = alpha / h^2
    dlam   = (-C - alpha~ * lam) / (sum_k w_k |g_k|^2 + alpha~)
    x_k   += w_k * g_k * dlam,   lam += dlam
Contacts with the floor / walls are unilateral (C = n.x - d >= 0) with alpha = 0, projected only
while violated, plus position-based Coulomb friction (Macklin et al. 2014).
Constraints are projected one after another (Gauss-Seidel).
3-vectors are tuples (x, y, z): numba keeps them in registers, no allocation."""
import numba as nb
import numpy as np

jit = nb.njit(cache=True, inline="always")


# 3-vectors
@jit
def vec(a, i):
    return (a[i, 0], a[i, 1], a[i, 2])


@jit
def add(a, b):
    return (a[0] + b[0], a[1] + b[1], a[2] + b[2])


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
def cross(a, b):
    return (a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0])


@jit
def norm(a):
    return np.sqrt(dot(a, a))


@jit
def axpy(x, i, s, u):
    """x[i] += s * u"""
    x[i, 0] += s * u[0]
    x[i, 1] += s * u[1]
    x[i, 2] += s * u[2]


# constraints
@jit
def project_edge(x, w, i, j, L, lam, c, at):
    d = sub(vec(x, i), vec(x, j))
    l = norm(d)
    if l < 1e-12:
        return
    C = l / L - 1.0
    g = mul(d, 1.0 / (l * L))  # dC/dx_i;  dC/dx_j = -g
    dlam = (-C - at * lam[c]) / ((w[i] + w[j]) * dot(g, g) + at)
    lam[c] += dlam
    axpy(x, i, w[i] * dlam, g)
    axpy(x, j, -w[j] * dlam, g)


@jit
def project_tet(x, w, t, V0, lam, c, at):
    a, p, q, r = t[0], t[1], t[2], t[3]
    xa = vec(x, a)
    e1, e2, e3 = sub(vec(x, p), xa), sub(vec(x, q), xa), sub(vec(x, r), xa)
    s = 1.0 / (6.0 * V0)
    C = dot(e1, cross(e2, e3)) * s - 1.0  # V/V0 - 1, V = e1.(e2 x e3)/6
    g1 = mul(cross(e2, e3), s)  # dC/dx_p
    g2 = mul(cross(e3, e1), s)  # dC/dx_q
    g3 = mul(cross(e1, e2), s)  # dC/dx_r
    g0 = mul(add(add(g1, g2), g3), -1.0)  # dC/dx_a
    denom = w[a] * dot(g0, g0) + w[p] * dot(g1, g1) + w[q] * dot(g2, g2) + w[r] * dot(g3, g3) + at
    if denom < 1e-20:
        return
    dlam = (-C - at * lam[c]) / denom
    lam[c] += dlam
    axpy(x, a, w[a] * dlam, g0)
    axpy(x, p, w[p] * dlam, g1)
    axpy(x, q, w[q] * dlam, g2)
    axpy(x, r, w[r] * dlam, g3)


@jit
def project_drag(x, w, i, target, lam, at):
    """Soft attachment C = |x_i - target|, gradient n = (x_i - target) / C."""
    d = sub(vec(x, i), target)
    C = norm(d)
    if C < 1e-9:
        return
    n = mul(d, 1.0 / C)
    dlam = (-C - at * lam[0]) / (w[i] + at)
    lam[0] += dlam
    axpy(x, i, w[i] * dlam, n)


@jit
def project_contact(x, xprev, i, plane, mu_s, mu_k):
    """Half-space n.x >= d: push back along n, then friction on this substep's tangential motion."""
    n, off = (plane[0], plane[1], plane[2]), plane[3]
    depth = off - dot(vec(x, i), n)
    if depth <= 0.0:
        return
    axpy(x, i, depth, n)
    dx = sub(vec(x, i), vec(xprev, i))
    t = sub(dx, mul(n, dot(dx, n)))  # tangential motion
    lt = norm(t)
    if lt < mu_s * depth:
        f = 1.0  # static: stick
    elif lt > 0.0:
        f = min(mu_k * depth / lt, 1.0)  # kinetic: slow down
    else:
        f = 0.0
    axpy(x, i, -f, t)


# one constraint type
@nb.njit(cache=True)
def solve_edges(x, w, edges, L, lam, at):
    for c in range(len(edges)):
        project_edge(x, w, edges[c, 0], edges[c, 1], L[c], lam, c, at)


@nb.njit(cache=True)
def solve_tets(x, w, tets, V0, lam, at):
    for c in range(len(tets)):
        project_tet(x, w, tets[c], V0[c], lam, c, at)


@nb.njit(cache=True)
def solve_contacts(x, xprev, w, planes, mu_s, mu_k):
    for i in range(x.shape[0]):
        if w[i] > 0.0:
            for p in range(planes.shape[0]):
                project_contact(x, xprev, i, planes[p], mu_s, mu_k)


# time stepping
@nb.njit(cache=True)
def advance(x, v, w, xprev, edges, L, lam_e, tets, V0, lam_v,
            alpha_e, alpha_v, gvec, planes, mu_s, mu_k,
            drag_i, drag_t, alpha_drag, h, iters, count):
    """`count` substeps of size h. alpha < 0 disables that constraint type; drag_i < 0: no drag."""
    g = (gvec[0], gvec[1], gvec[2])
    target = (drag_t[0], drag_t[1], drag_t[2])
    lam_d = np.zeros(1)
    for _ in range(count):
        for i in range(x.shape[0]):  # predict
            xprev[i] = x[i]
            if w[i] > 0.0:
                axpy(v, i, h, g)
                axpy(x, i, h, vec(v, i))
        lam_e[:] = 0.0
        lam_v[:] = 0.0
        lam_d[0] = 0.0
        for _ in range(iters):
            if alpha_e >= 0.0:
                solve_edges(x, w, edges, L, lam_e, alpha_e / (h * h))
            if alpha_v >= 0.0:
                solve_tets(x, w, tets, V0, lam_v, alpha_v / (h * h))
            if drag_i >= 0:
                project_drag(x, w, drag_i, target, lam_d, alpha_drag / (h * h))
            solve_contacts(x, xprev, w, planes, mu_s, mu_k)
        for i in range(x.shape[0]):  # v = (x - x_prev) / h
            for k in range(3):
                v[i, k] = (x[i, k] - xprev[i, k]) / h
