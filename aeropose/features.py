"""Per-person feature vector for asana recognition: 12 joint angles + 9 limb-vs-vertical tilts + aspect ratio."""
import numpy as np
from .config import ANGLE_NAMES

# (name, proximal landmark(s), distal landmark(s)); vector points "downward along the body" so upright standing = 0 deg
TILT_SEGMENTS = [
    ("tilt_spine", (11, 12), (23, 24)),
    ("tilt_left_upper_arm", (11,), (13,)), ("tilt_right_upper_arm", (12,), (14,)),
    ("tilt_left_forearm", (13,), (15,)), ("tilt_right_forearm", (14,), (16,)),
    ("tilt_left_thigh", (23,), (25,)), ("tilt_right_thigh", (24,), (26,)),
    ("tilt_left_shin", (25,), (27,)), ("tilt_right_shin", (26,), (28,)),
]
FEATURE_NAMES = list(ANGLE_NAMES) + [s[0] for s in TILT_SEGMENTS] + ["aspect"]


def _mirror_index():
    idx = []
    for n in FEATURE_NAMES:
        m = n.replace("left", "@").replace("right", "left").replace("@", "right")
        idx.append(FEATURE_NAMES.index(m))
    return np.array(idx)


MIRROR_IDX = _mirror_index()


def mirror_features(X):
    """Swap left/right (data augmentation: a mirrored person is still the same asana)."""
    return np.asarray(X)[..., MIRROR_IDX]


def compute_features(theta, astatus, img_px, conf, min_conf=0.3):
    """theta/astatus: (12,) from the tracker; img_px: (33,2) pixels; conf: (33,). NaN marks unusable features."""
    f = np.full(len(FEATURE_NAMES), np.nan)
    for k in range(len(ANGLE_NAMES)):
        if astatus[k] < 2 and np.isfinite(theta[k]):
            f[k] = theta[k]
    for j, (_, prox, dist) in enumerate(TILT_SEGMENTS):
        if all(conf[i] >= min_conf for i in prox + dist):
            v = img_px[list(dist)].mean(0) - img_px[list(prox)].mean(0)
            n = np.hypot(*v)
            if n > 1e-6:
                f[len(ANGLE_NAMES) + j] = np.degrees(np.arccos(np.clip(v[1] / n, -1, 1)))
    sel = conf >= min_conf
    if sel.sum() >= 4:
        pts = img_px[sel]
        w, h = np.ptp(pts[:, 0]), np.ptp(pts[:, 1])
        f[-1] = min(h / max(w, 1e-6), 10.0)
    return f
