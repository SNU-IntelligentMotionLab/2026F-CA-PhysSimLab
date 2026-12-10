"""Scene setups. Each module exposes:
  NAME, VIEW ("2d" side view or "3d" orbit), DEFAULTS (parameter overrides),
  K_RANGE / KPBD_RANGE / KPBD_LOG (stiffness slider ranges),
  SUBSTEPS (per-method default substeps), CAMERA dict(target, yaw, pitch, dist),
  SUPPORT (list of quads drawn as the fixture), build(res) -> physsim.scenes.mesh.Mesh."""
from physsim.scenes import beam2d, beam3d, spring

SCENES = {"beam2d": beam2d, "beam3d": beam3d, "spring": spring}
