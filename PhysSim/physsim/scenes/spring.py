"""Single spring hanging from the ceiling: fixed node at the origin, 1 kg bob below.
Starts stretched by STRETCH with no gravity, so it oscillates about the rest length."""
import numpy as np

from physsim.scenes.mesh import Mesh

NAME = "Hanging spring"
VIEW = "2d"
LENGTH = 1.0  # rest length [m]
MASS = 1.0    # bob mass [kg]
STRETCH = 0.3  # initial extension [m]
DEFAULTS = dict(k=100.0, k_pbd=1.1e-4, gravity=0.0)
K_RANGE = (10.0, 1e7)
KPBD_RANGE = (1e-6, 1.0)
KPBD_LOG = True
CAMERA = dict(target=(0.0, -0.7, 0.0), yaw=0.0, pitch=0.0, dist=3.5)
SUPPORT = [np.array([(-0.4, 0.01, 0), (0.4, 0.01, 0), (0.4, 0.06, 0), (-0.4, 0.06, 0)])]


def build(res):
    X = np.array([[0.0, 0.0, 0.0], [0.0, -LENGTH, 0.0]])
    X0 = np.array([[0.0, 0.0, 0.0], [0.0, -LENGTH - STRETCH, 0.0]])
    return Mesh(X, np.array([[0, 1]]), np.zeros((0, 3), np.int64),
                np.array([MASS, MASS]), np.array([True, False]), X0)
