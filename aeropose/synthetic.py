"""Synthetic skeletons for tests (no camera / MediaPipe needed) - also handy for demos of the logic."""
import numpy as np
from .multi_pose import Detection, bbox_from_landmarks


def _rot(v, a):
    c, s = np.cos(a), np.sin(a)
    return np.array([c * v[0] - s * v[1], s * v[0] + c * v[1]])


def make_person(cx=320.0, hip_y=300.0, height_px=300.0, arms="down", elbow_bend=0.0, feet_half=0.05,
                fold=0.0, hide=(), rng=None, W=640, H=480):
    """Frontal skeleton in metres (hip-centred; x right, y down, z toward the camera), then projected to pixels.
    arms: 'down' | 'up'; elbow_bend in radians; feet_half = half distance between ankles (m); fold = forward bend (rad)."""
    P = np.zeros((33, 3))
    P[0] = [0, -0.68, 0]; P[7] = [0.08, -0.66, 0]; P[8] = [-0.08, -0.66, 0]
    for i in (1, 2, 3, 4, 5, 6, 9, 10):
        P[i] = [0.02 * (1 if i % 2 else -1), -0.70, 0]
    for sgn, (sh, el, wr, hd, hip, kn, an, hl, ft) in {1: (11, 13, 15, 17, 23, 25, 27, 29, 31),
                                                       -1: (12, 14, 16, 18, 24, 26, 28, 30, 32)}.items():
        P[sh] = [0.19 * sgn, -0.50, 0]
        up = np.array([0.0, -1.0]) if arms == "up" else np.array([0.02 * sgn, 1.0])
        up = up / np.linalg.norm(up)
        P[el, :2] = P[sh, :2] + 0.28 * up
        P[wr, :2] = P[el, :2] + 0.25 * _rot(up, elbow_bend * sgn)
        P[hd, :2] = P[wr, :2] + 0.06 * _rot(up, elbow_bend * sgn)
        P[19 + (0 if sgn == 1 else 1), :2] = P[hd, :2]
        P[21 + (0 if sgn == 1 else 1), :2] = P[hd, :2]
        P[hip] = [0.09 * sgn, 0, 0]
        P[an] = [feet_half * sgn, 0.84, 0]
        P[kn] = [(0.09 * sgn + feet_half * sgn) / 2, 0.42, 0]
        P[hl] = P[an] + [0, 0.05, 0]
        P[ft] = P[an] + [0.03 * sgn, 0.1, 0]
    if fold:                                                  # forward bend about the hip (x axis), upper body only
        up_idx = list(range(0, 23))
        c, s = np.cos(fold), np.sin(fold)
        y, z = P[up_idx, 1].copy(), P[up_idx, 2].copy()
        P[up_idx, 1], P[up_idx, 2] = y * c - z * s, y * s + z * c
    if rng is not None:
        P = P + rng.normal(0, 0.004, P.shape)
    sc = height_px / 1.7
    px = np.stack([cx + P[:, 0] * sc, hip_y + P[:, 1] * sc], 1)
    conf = np.full(33, 0.95)
    for i in hide:
        conf[i] = 0.05
    return Detection(px, P.copy(), conf, bbox_from_landmarks(px, conf, W, H))


class FakeExtractor:
    """Drop-in for MultiPoseExtractor. `script(frame_idx) -> list[Detection]`."""
    def __init__(self, script):
        self.script, self.n = script, 0

    def process(self, frame, ts_ms):
        d = self.script(self.n)
        self.n += 1
        return d
