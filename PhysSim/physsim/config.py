"""Initial simulation parameters (Init restores these); scenes may override some (scene.DEFAULTS)."""
DEFAULTS = dict(
    method=3,          # XPBD
    k=2.0e4,           # spring stiffness [N/m]
    rigid=False,       # XPBD only: alpha = 0 (k -> infinity)
    k_pbd=0.95,        # PBD stiffness in [0, 1] (per substep, iteration-corrected)
    gravity=9.81,      # [m/s^2], -y
    substeps=10,
    iters=10,
)
