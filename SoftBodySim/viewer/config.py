"""Viewer constants."""
FPS = 30                # display / simulation rate
DT = 1.0 / FPS          # one simulation step per displayed frame
DRAG_K = 5000.0         # [N/m] mouse drag stiffness (XPBD attachment, alpha = 1/DRAG_K)
STEP_TIMEOUT = 1.0      # [s] a step taking longer than this is stopped and paused
W, H = 1280, 800        # initial window size
CAMERA = dict(target=(0.0, 0.6, 0.0), yaw=30.0, pitch=22.0, dist=6.5)
