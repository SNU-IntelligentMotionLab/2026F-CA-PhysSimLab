"""XPBD soft bodies: Kuhn-tetrahedralized assets with edge-length / tet-volume constraints,
a floor and four walls (at the floor's edges)."""
from softbodysim.mesh import TetMesh, asset_names, load
from softbodysim.sim import SoftBody

__all__ = ["TetMesh", "asset_names", "load", "SoftBody"]
