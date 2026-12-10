"""PhysSim: mass-spring particle systems (hanging spring, 2D / 3D beams) with
Explicit Euler, RK4, PBD and XPBD.

run: python main.py [--res n]   beam2d: n x 4n squares, beam3d: n x n x 4n cubes (n default 5)

Scene, method and all parameters are in the panel. Esc quits.
Mouse: left-drag a particle to pull it, left-drag empty space to orbit (3D), right-drag pan, wheel zoom.
"""
import argparse

from viewer import App

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Mass-spring scenes: Euler / RK4 / PBD / XPBD")
    ap.add_argument("--res", type=int, default=5, help="beam n -> 2D n x 4n, 3D n x n x 4n cells (default 5)")
    args = ap.parse_args()
    App(args.res).run()
