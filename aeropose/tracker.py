"""Persistent person IDs across frames + one confidence-gated Kalman filter per person."""
import numpy as np
from .config import Config
from .kalman_gate import GatedKalman
from .angles import angle_sequence


def iou(a, b):
    x1, y1, x2, y2 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ua if ua > 0 else 0.0


def center_dist(a, b):
    return float(np.hypot((a[0] + a[2]) / 2 - (b[0] + b[2]) / 2, (a[1] + a[3]) / 2 - (b[1] + b[3]) / 2))


class Track:
    def __init__(self, tid, det, cfg, fps):
        self.id, self.cfg, self.hits, self.missed = tid, cfg, 0, 0
        self.kf = GatedKalman.from_config(cfg, 33, fps)
        self.bbox = det.bbox
        self.pos = self.lstatus = self.theta = self.astatus = None
        self.img_px, self.conf = det.img_px, det.conf
        self.update(det, 1.0 / fps)

    @property
    def confirmed(self):
        return self.hits >= 3                     # ignore one-frame ghosts

    def update(self, det, dt):
        self.kf.set_dt(dt)
        self.pos, self.lstatus = self.kf.step(det.world, det.conf)
        th, ast = angle_sequence(self.pos[None], self.lstatus[None])
        self.theta, self.astatus = th[0], ast[0]
        self.bbox = tuple(0.6 * np.array(det.bbox) + 0.4 * np.array(self.bbox))
        self.img_px, self.conf = det.img_px, det.conf
        self.hits += 1
        self.missed = 0

    def coast(self, dt):
        self.kf.set_dt(dt)
        self.kf.step(np.full((33, 3), np.nan), np.zeros(33))
        self.missed += 1


class PersonTracker:
    def __init__(self, cfg=None, fps=30.0, max_missed=20):
        self.cfg, self.fps, self.max_missed = cfg or Config(), fps, max_missed
        self.tracks, self.next_id = [], 1

    def update(self, dets, dt=None):
        dt = dt or 1.0 / self.fps
        cands = []
        for ti, t in enumerate(self.tracks):
            for di, d in enumerate(dets):
                ov = iou(t.bbox, d.bbox)
                cd = center_dist(t.bbox, d.bbox) / max(t.bbox[3] - t.bbox[1], 1.0)
                if ov > 0.05 or cd < 0.6:
                    cands.append((ov - 0.5 * cd, ti, di))
        cands.sort(reverse=True)
        used_t, used_d = set(), set()
        for _, ti, di in cands:
            if ti in used_t or di in used_d:
                continue
            used_t.add(ti); used_d.add(di)
            self.tracks[ti].update(dets[di], dt)
        for ti, t in enumerate(self.tracks):
            if ti not in used_t:
                t.coast(dt)
        self.tracks = [t for t in self.tracks if t.missed <= self.max_missed]
        for di, d in enumerate(dets):
            if di not in used_d:
                self.tracks.append(Track(self.next_id, d, self.cfg, 1.0 / dt))
                self.next_id += 1
        return [t for t in self.tracks if t.missed == 0 and t.confirmed]
