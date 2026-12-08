"""Multi-person pose extraction with MediaPipe Pose Landmarker (num_poses > 1)."""
from dataclasses import dataclass
import numpy as np
import cv2
from .config import Config


@dataclass
class Detection:
    img_px: np.ndarray   # (33,2) pixel coordinates (for drawing + 2D features)
    world: np.ndarray    # (33,3) metres, hip-centred (for 3D angles)
    conf: np.ndarray     # (33,) confidence used for gating
    bbox: tuple          # (x1, y1, x2, y2) pixels


def bbox_from_landmarks(px, conf, w, h, pad=0.06, min_conf=0.3):
    sel = conf >= min_conf
    pts = px[sel] if sel.sum() >= 4 else px
    x1, y1 = pts.min(axis=0)
    x2, y2 = pts.max(axis=0)
    pw, ph = (x2 - x1) * pad, (y2 - y1) * pad
    return (float(max(0, x1 - pw)), float(max(0, y1 - ph)), float(min(w - 1, x2 + pw)), float(min(h - 1, y2 + ph)))


class MultiPoseExtractor:
    def __init__(self, model_path=None, cfg=None, max_people=4, min_det=0.5, min_pres=0.5, min_track=0.5):
        import mediapipe as mp
        from mediapipe.tasks import python as mp_python
        from mediapipe.tasks.python import vision
        from .pose_extractor import ensure_model, DEFAULT_MODEL
        self._mp = mp
        self.cfg = cfg or Config()
        opts = vision.PoseLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_path=ensure_model(model_path or DEFAULT_MODEL)),
            running_mode=vision.RunningMode.VIDEO, num_poses=max_people,
            min_pose_detection_confidence=min_det, min_pose_presence_confidence=min_pres,
            min_tracking_confidence=min_track)
        self.lm = vision.PoseLandmarker.create_from_options(opts)
        self._last_ts = -1

    def process(self, bgr, ts_ms):
        """Return a list of Detection (one per person found). ts_ms must increase."""
        ts_ms = max(int(ts_ms), self._last_ts + 1)
        self._last_ts = ts_ms
        h, w = bgr.shape[:2]
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        res = self.lm.detect_for_video(self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=rgb), ts_ms)
        dets = []
        for lms, wl in zip(res.pose_landmarks or [], res.pose_world_landmarks or []):
            px = np.array([[p.x * w, p.y * h] for p in lms], float)
            world = np.array([[p.x, p.y, p.z] for p in wl], float)
            vis = np.array([p.visibility if p.visibility is not None else 0.0 for p in wl], float)
            pres = np.array([p.presence if p.presence is not None else 0.0 for p in wl], float)
            conf = {"visibility": vis, "presence": pres, "min": np.minimum(vis, pres)}[self.cfg.conf_field]
            dets.append(Detection(px, world, conf, bbox_from_landmarks(px, conf, w, h)))
        return dets
