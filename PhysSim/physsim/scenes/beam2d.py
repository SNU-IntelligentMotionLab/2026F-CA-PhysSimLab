"""2D cantilever: n x 4n quads, each split into 2 triangles; left end fixed."""
import numpy as np

from physsim.mesh import beam_2d

NAME = "2D beam"
VIEW = "2d"
DEFAULTS = {}
SUBSTEPS = {0: 1000, 1: 100}  # Explicit Euler, RK4
K_RANGE = (5000.0, 1e7)
KPBD_RANGE = (0.5, 1.0)
KPBD_LOG = False
CAMERA = dict(target=(0.45, -0.2, 0.0), yaw=0.0, pitch=0.0, dist=3.5)
SUPPORT = [np.array([(-0.06, -0.45, 0), (-0.01, -0.45, 0), (-0.01, 0.45, 0), (-0.06, 0.45, 0)])]
THICKNESS = 0.1  # out-of-plane thickness [m]


def build(res):
    return beam_2d(res, thickness=THICKNESS)
