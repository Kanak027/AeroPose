"""MediaPipe Pose Landmarker wrapper (Tasks API). Returns 3D world landmarks + confidence fields."""
import os, urllib.request
from dataclasses import dataclass
import numpy as np
import cv2
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision
from .config import Config

MODEL_URL = ("https://storage.googleapis.com/mediapipe-models/pose_landmarker/"
             "pose_landmarker_full/float16/latest/pose_landmarker_full.task")
DEFAULT_MODEL = os.path.join("models", "pose_landmarker_full.task")


def ensure_model(path=DEFAULT_MODEL):
    if not os.path.exists(path):
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        print(f"Downloading pose model to {path} ...")
        urllib.request.urlretrieve(MODEL_URL, path)
    return path


@dataclass
class FramePose:
    world: np.ndarray   # (33,3) metres, hip-centred (MediaPipe world coordinates)
    conf: np.ndarray    # (33,) confidence used for gating
    image: np.ndarray   # (33,2) normalised image coords (for drawing only)


class PoseExtractor:
    def __init__(self, model_path=None, cfg=None, min_det=0.5, min_pres=0.5, min_track=0.5):
        self.cfg = cfg or Config()
        model_path = ensure_model(model_path or DEFAULT_MODEL)
        opts = vision.PoseLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_path=model_path),
            running_mode=vision.RunningMode.VIDEO,
            num_poses=1,
            min_pose_detection_confidence=min_det,
            min_pose_presence_confidence=min_pres,
            min_tracking_confidence=min_track,
        )
        self.lm = vision.PoseLandmarker.create_from_options(opts)
        self._last_ts = -1

    def process(self, bgr, ts_ms):
        """Return FramePose, or None when no person is found. ts_ms must increase."""
        ts_ms = max(int(ts_ms), self._last_ts + 1)
        self._last_ts = ts_ms
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        res = self.lm.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb), ts_ms)
        if not res.pose_world_landmarks:
            return None
        w = res.pose_world_landmarks[0]
        im = res.pose_landmarks[0]
        world = np.array([[p.x, p.y, p.z] for p in w], float)
        vis = np.array([p.visibility if p.visibility is not None else 0.0 for p in w], float)
        pres = np.array([p.presence if p.presence is not None else 0.0 for p in w], float)
        conf = {"visibility": vis, "presence": pres, "min": np.minimum(vis, pres)}[self.cfg.conf_field]
        image = np.array([[p.x, p.y] for p in im], float)
        return FramePose(world, conf, image)


def extract_video(path, stride=1, cfg=None, model_path=None, progress=True, progress_cb=None):
    """Run the detector over a video file. Returns dict(world (T,33,3), conf (T,33), fps)."""
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise IOError(f"Cannot open {path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 1
    ext = PoseExtractor(model_path, cfg)
    world, conf, idx = [], [], 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if idx % stride == 0:
            fp = ext.process(frame, 1000.0 * idx / fps)
            if fp is None:
                world.append(np.full((33, 3), np.nan)); conf.append(np.zeros(33))
            else:
                world.append(fp.world); conf.append(fp.conf)
        idx += 1
        if progress_cb and idx % 20 == 0:
            progress_cb(min(idx / total, 1.0))
        if progress and idx % 100 == 0:
            print(f"  processed {idx} frames", end="\r")
    cap.release()
    print(f"\nExtracted {len(world)} frames at effective {fps / stride:.1f} fps")
    return {"world": np.array(world), "conf": np.array(conf), "fps": fps / stride}
