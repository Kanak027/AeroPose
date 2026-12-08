"""Rule-based posture correction (no reference video needed) - the approach shown in the demo video.

Two rule sources, same JSON schema:
  aeropose/data/rules_seed.json        hand-written, geometric rules (DRAFT thresholds; review with an instructor)
  aeropose/data/rules_calibrated.json  produced by tools/calibrate_rules.py from your dataset (per-asana angle ranges)
Check types:  {"feature","op":"min"|"max","value","msg", "when":"arms_overhead"|"!arms_overhead", "keep":true}
              {"feature","op":"range","lo","hi","msg_low","msg_high"}
'keep' seed checks are retained even when calibrated ranges exist for that asana.
"""
import json
import os
from dataclasses import dataclass
import numpy as np
from .config import ANGLE_NAMES
from .asana_clf import normalize_key

DATA = os.path.join(os.path.dirname(__file__), "data")

# short imperative cues: kind -> (message if angle is TOO SMALL, message if angle is TOO LARGE)
SHORT = {
    "elbow": ("Straighten your {side} elbow", "Bend your {side} elbow slightly"),
    "knee": ("Straighten your {side} knee", "Bend your {side} knee slightly"),
    "hip": ("Straighten your waist a little", "Bend your waist more"),
    "shoulder": ("Raise your {side} arm", "Lower your {side} arm"),
}
CALIBRATE_FEATURES = [n for n in ANGLE_NAMES if n.split("_", 1)[1] in SHORT]


@dataclass
class Issue:
    msg: str
    feature: str
    value: float
    bound: float


def measurements(theta, astatus, pos, lstatus, img_px):
    """Everything rules may refer to, as {name: float}. NaN = not reliably measurable."""
    m = {n: (float(theta[k]) if astatus[k] == 0 and np.isfinite(theta[k]) else np.nan) for k, n in enumerate(ANGLE_NAMES)}
    ok = lambda *ids: all(lstatus[i] < 2 for i in ids)
    m["feet_gap_ratio"] = np.nan
    if ok(11, 12, 27, 28):
        sw = float(np.linalg.norm(pos[11] - pos[12]))
        if sw > 0.05:
            m["feet_gap_ratio"] = float(np.linalg.norm(pos[27] - pos[28])) / sw
    m["arms_overhead"] = np.nan
    if ok(11, 12, 15, 16):                                   # wrists clearly above shoulders in the image (y grows downward)
        m["arms_overhead"] = float(img_px[15, 1] < img_px[11, 1] and img_px[16, 1] < img_px[12, 1])
    return m


class RuleEngine:
    def __init__(self, seed_path=None, calibrated_path=None):
        seed_path = seed_path or os.path.join(DATA, "rules_seed.json")
        calibrated_path = calibrated_path or os.path.join(DATA, "rules_calibrated.json")
        self.seed = self._load(seed_path)
        self.calibrated = self._load(calibrated_path)

    @staticmethod
    def _load(path):
        if path and os.path.exists(path):
            with open(path) as f:
                return {normalize_key(k): v["checks"] for k, v in json.load(f).get("asanas", {}).items()}
        return {}

    def has_rules(self, asana):
        k = normalize_key(asana)
        return k in self.seed or k in self.calibrated

    def checks_for(self, asana):
        k = normalize_key(asana)
        cal = self.calibrated.get(k, [])
        seed = self.seed.get(k, [])
        return cal + [c for c in seed if c.get("keep")] if cal else seed

    def check(self, asana, m):
        issues = []
        for c in self.checks_for(asana):
            v = m.get(c["feature"], np.nan)
            if not np.isfinite(v):
                continue
            w = c.get("when")
            if w:
                flag = m.get(w.lstrip("!"), np.nan)
                if not np.isfinite(flag) or (flag == 1.0) == w.startswith("!"):
                    continue
            if c["op"] == "min" and v < c["value"]:
                issues.append(Issue(c["msg"], c["feature"], v, c["value"]))
            elif c["op"] == "max" and v > c["value"]:
                issues.append(Issue(c["msg"], c["feature"], v, c["value"]))
            elif c["op"] == "range":
                if v < c["lo"]:
                    issues.append(Issue(c["msg_low"], c["feature"], v, c["lo"]))
                elif v > c["hi"]:
                    issues.append(Issue(c["msg_high"], c["feature"], v, c["hi"]))
        seen, out = set(), []
        for i in issues:                                      # drop duplicates such as left/right "Bend your waist more"
            if i.msg not in seen:
                seen.add(i.msg); out.append(i)
        return out


def calibrate_rules(video_medians, pct=(10, 90), margin=8.0, min_videos=8):
    """video_medians: {asana: array (n_videos, n_features) in FEATURE_NAMES order}. One median per video, so each
    participant/take counts once. Bands = [P10 - margin, P90 + margin]. ASSUMES the dataset performances are correct."""
    from .features import FEATURE_NAMES
    out = {}
    for asana, M in video_medians.items():
        M = np.asarray(M, float)
        checks = []
        for name in CALIBRATE_FEATURES:
            col = M[:, FEATURE_NAMES.index(name)]
            col = col[np.isfinite(col)]
            if len(col) < min_videos:
                continue
            lo, hi = np.percentile(col, pct[0]) - margin, np.percentile(col, pct[1]) + margin
            side, kind = (name.split("_", 1)[0], name.split("_", 1)[1])
            low_msg, high_msg = SHORT[kind]
            checks.append({"feature": name, "op": "range", "lo": round(float(lo), 1), "hi": round(float(hi), 1),
                           "msg_low": low_msg.format(side=side), "msg_high": high_msg.format(side=side),
                           "n_videos": int(len(col))})
        if checks:
            out[normalize_key(asana)] = {"checks": checks}
    return {"version": 1, "note": "Calibrated from dataset: assumes the recorded performances are correct.",
            "percentiles": list(pct), "margin_deg": margin, "asanas": out}
