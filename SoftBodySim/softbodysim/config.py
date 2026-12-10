"""Initial parameters (Init button). Stiffness k is per normalized constraint (C = l/L - 1, ...),
compliance alpha = 1/k; 'rigid' means alpha = 0."""
WALLS = 3.0  # floor half width [m], walls at its edges

DEFAULTS = dict(
    substeps=10,
    iters=10,
    gravity=9.81,
    mu_s=0.6,            # static friction (floor and walls)
    mu_k=0.4,            # kinetic friction
    use_edge=True, k_edge=200.0, rigid_edge=False,
    use_vol=True, k_vol=200.0, rigid_vol=False,
)
