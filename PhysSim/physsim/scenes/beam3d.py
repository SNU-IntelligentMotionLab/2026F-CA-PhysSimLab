"""3D cantilever: n x n x 4n cubes, each split into 6 Kuhn tetrahedra; x = 0 face fixed."""
import numpy as np

from physsim.mesh import beam_3d

NAME = "3D beam"
VIEW = "3d"
DEFAULTS = {}
SUBSTEPS = {0: 1000, 1: 100}  # Explicit Euler, RK4
K_RANGE = (5000.0, 1e7)
KPBD_RANGE = (0.5, 1.0)
KPBD_LOG = False
CAMERA = dict(target=(0.9, -0.3, 0.0), yaw=35.0, pitch=20.0, dist=4.2)
SUPPORT = [np.array([(-0.01, -0.45, -0.45), (-0.01, 0.45, -0.45),
                     (-0.01, 0.45, 0.45), (-0.01, -0.45, 0.45)])]


def build(res):
    return beam_3d(res)
