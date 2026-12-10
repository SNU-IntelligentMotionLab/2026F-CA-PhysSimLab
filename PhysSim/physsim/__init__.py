"""PhysSim: mass-spring scenes (cantilever beams, hanging spring) simulated with explicit Euler, explicit RK4, PBD and XPBD."""
from physsim.scenes import SCENES
from physsim.sim import MassSpringSim
from physsim.solvers import METHODS

__all__ = ["MassSpringSim", "METHODS", "SCENES"]
