"""landmarks -> Kalman-gated positions -> 3D joint angles. Used by both offline and live paths."""
import numpy as np
from .config import Config
from .kalman_gate import GatedKalman
from .angles import angle_sequence


def landmarks_to_features(world, conf, fps, cfg=None):
    cfg = cfg or Config()
    kf = GatedKalman.from_config(cfg, world.shape[1], fps)
    pos = np.empty_like(world)
    lst = np.empty(world.shape[:2], int)
    for t in range(len(world)):
        pos[t], lst[t] = kf.step(world[t], conf[t])
    theta, ast = angle_sequence(pos, lst)
    return {"theta": theta, "status": ast, "fps": np.array(fps)}


def save_features(path, feats, **extra):
    np.savez_compressed(path, **feats, **extra)


def load_features(path):
    from .config import ANGLE_NAMES
    d = np.load(path, allow_pickle=False)
    out = {k: d[k] for k in d.files}
    if out["theta"].shape[1] != len(ANGLE_NAMES):
        raise ValueError(f"{path} was built with {out['theta'].shape[1]} joint angles but this version uses "
                         f"{len(ANGLE_NAMES)}. Rebuild the reference from its video.")
    return out


def coverage_report(feats):
    """Fraction of frames in which each angle is usable (measured or low-confidence). Check this on every reference."""
    from .config import ANGLE_NAMES
    usable = (feats["status"] < 2) & np.isfinite(feats["theta"])
    return {n: float(usable[:, k].mean()) for k, n in enumerate(ANGLE_NAMES)}
