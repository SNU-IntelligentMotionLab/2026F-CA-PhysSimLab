"""Viewer constants."""
FPS = 30                # display / simulation rate
DT = 1.0 / FPS          # one simulation step per displayed frame
DRAG_K = 300.0          # [N/m] mouse spring (external force)
STEP_TIMEOUT = 1.0      # [s] a step taking longer than this is stopped and paused
W, H = 1280, 800        # initial window size
