"""Asynchronous MediaPipe Pose Landmarker processing for one live camera stream."""

from collections import deque
from dataclasses import dataclass
import os
from pathlib import Path
import threading
import time

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision

from ..angles import angle_sequence
from ..config import CONNECTIONS, Config
from ..config import MEASURED, PREDICTED, UNRELIABLE
from ..kalman_gate import GatedKalman
from ..pose_extractor import ensure_model


class LiveProcessingError(RuntimeError):
    """Raised when asynchronous pose processing cannot continue."""


@dataclass(frozen=True)
class ProcessedPose:
    timestamp_ms: int
    has_person: bool
    world: np.ndarray
    confidence: np.ndarray
    image_px: np.ndarray
    positions: np.ndarray
    landmark_status: np.ndarray
    angles: np.ndarray
    angle_status: np.ndarray
    out_of_frame: bool
    latency_ms: float
    processing_fps: float


class LivePoseProcessor:
    def __init__(self, model_path=None, cfg=None, stale_after_ms=1000, clock=time.monotonic):
        self.cfg = cfg or Config()
        self.stale_after_ms = int(stale_after_ms)
        self._clock = clock
        if model_path is None:
            resolved_model = ensure_model()
        else:
            resolved_model = os.fspath(model_path)
            if not Path(resolved_model).is_file():
                raise FileNotFoundError(f"Pose model does not exist: {resolved_model}")

        self._lock = threading.Lock()
        self._latest_raw = None
        self._callback_error = None
        self._submitted_at = {}
        self._last_submitted_ts = -1
        self._last_consumed_ts = -1
        self._last_filter_ts = None
        self._completion_times = deque(maxlen=60)
        self._closed = False
        self._kalman = GatedKalman.from_config(self.cfg, 33, 30.0)

        options = vision.PoseLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_path=resolved_model),
            running_mode=vision.RunningMode.LIVE_STREAM,
            num_poses=1,
            min_pose_detection_confidence=0.5,
            min_pose_presence_confidence=0.5,
            min_tracking_confidence=0.5,
            result_callback=self._on_result,
        )
        try:
            self._landmarker = vision.PoseLandmarker.create_from_options(options)
        except Exception as exc:
            raise LiveProcessingError(f"Could not initialize the pose model: {exc}") from exc

    def submit(self, rgb_frame, timestamp_ms=None):
        if self._closed:
            raise LiveProcessingError("Pose processor is closed.")
        frame = np.asarray(rgb_frame)
        if frame.ndim != 3 or frame.shape[2] != 3 or frame.dtype != np.uint8:
            raise ValueError("Expected an RGB uint8 frame with shape (height, width, 3).")
        requested = int(self._clock() * 1000) if timestamp_ms is None else int(timestamp_ms)
        ts = max(requested, self._last_submitted_ts + 1)
        self._last_submitted_ts = ts
        with self._lock:
            self._submitted_at[ts] = self._clock()
            if len(self._submitted_at) > 120:
                for old_ts in sorted(self._submitted_at)[:-60]:
                    self._submitted_at.pop(old_ts, None)
        try:
            image = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame)
            self._landmarker.detect_async(image, ts)
        except Exception as exc:
            with self._lock:
                self._submitted_at.pop(ts, None)
            raise LiveProcessingError(f"Could not submit camera frame to MediaPipe: {exc}") from exc
        return ts

    def _on_result(self, result, image, timestamp_ms):
        completed_at = self._clock()
        try:
            height, width = image.height, image.width
            if result.pose_world_landmarks and result.pose_landmarks:
                world_lms = result.pose_world_landmarks[0]
                image_lms = result.pose_landmarks[0]
                world = np.array([[p.x, p.y, p.z] for p in world_lms], dtype=float)
                visibility = np.array([p.visibility or 0.0 for p in world_lms], dtype=float)
                presence = np.array([p.presence or 0.0 for p in world_lms], dtype=float)
                confidence = {
                    "visibility": visibility,
                    "presence": presence,
                    "min": np.minimum(visibility, presence),
                }[self.cfg.conf_field]
                image_px = np.array([[p.x * width, p.y * height] for p in image_lms], dtype=float)
                has_person = True
            else:
                world = np.full((33, 3), np.nan)
                image_px = np.full((33, 2), np.nan)
                confidence = np.zeros(33, dtype=float)
                has_person = False
            with self._lock:
                submitted_at = self._submitted_at.pop(int(timestamp_ms), completed_at)
                if int(timestamp_ms) <= self._last_consumed_ts:
                    return
                if self._latest_raw is None or int(timestamp_ms) > self._latest_raw["timestamp_ms"]:
                    self._latest_raw = {
                        "timestamp_ms": int(timestamp_ms),
                        "world": world,
                        "confidence": confidence,
                        "image_px": image_px,
                        "width": width,
                        "height": height,
                        "has_person": has_person,
                        "latency_ms": max(0.0, (completed_at - submitted_at) * 1000.0),
                    }
                    self._completion_times.append(completed_at)
        except Exception as exc:
            with self._lock:
                self._callback_error = exc

    def poll_latest(self, now_ms=None):
        now = self._clock()
        with self._lock:
            if self._callback_error is not None:
                error, self._callback_error = self._callback_error, None
                raise LiveProcessingError(f"MediaPipe result callback failed: {error}") from error
            raw = self._latest_raw
            if raw is None or raw["timestamp_ms"] <= self._last_consumed_ts:
                return None
            self._last_consumed_ts = raw["timestamp_ms"]
            completion_times = tuple(self._completion_times)
        current_ms = int(now * 1000) if now_ms is None else int(now_ms)
        if current_ms - raw["timestamp_ms"] > self.stale_after_ms:
            return None
        if self._last_filter_ts is None:
            dt = 1.0 / 30.0
        else:
            dt = max((raw["timestamp_ms"] - self._last_filter_ts) / 1000.0, 1e-3)
        self._last_filter_ts = raw["timestamp_ms"]
        self._kalman.set_dt(dt)
        if raw["has_person"]:
            positions, landmark_status = self._kalman.step(raw["world"], raw["confidence"])
        else:
            positions, landmark_status = self._kalman.step(np.full((33, 3), np.nan), np.zeros(33))
        angles, angle_status = angle_sequence(positions[None], landmark_status[None])
        image_px = raw["image_px"]
        keypoints = image_px[[11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28]]
        finite_keypoints = keypoints[np.isfinite(keypoints).all(axis=1)]
        out_of_frame = bool(
            raw["has_person"]
            and len(finite_keypoints)
            and (
                (finite_keypoints[:, 0] < 0).any()
                or (finite_keypoints[:, 0] >= raw["width"]).any()
                or (finite_keypoints[:, 1] < 0).any()
                or (finite_keypoints[:, 1] >= raw["height"]).any()
            )
        )
        processing_fps = 0.0
        if len(completion_times) > 1:
            elapsed = completion_times[-1] - completion_times[0]
            if elapsed > 0:
                processing_fps = (len(completion_times) - 1) / elapsed
        return ProcessedPose(
            timestamp_ms=raw["timestamp_ms"],
            has_person=raw["has_person"],
            world=raw["world"].copy(),
            confidence=raw["confidence"].copy(),
            image_px=image_px.copy(),
            positions=positions,
            landmark_status=landmark_status,
            angles=angles[0],
            angle_status=angle_status[0],
            out_of_frame=out_of_frame,
            latency_ms=raw["latency_ms"],
            processing_fps=processing_fps,
        )

    @staticmethod
    def draw_skeleton(bgr_frame, pose):
        if pose is None or not pose.has_person:
            return bgr_frame
        colors = {MEASURED: (0, 200, 0), PREDICTED: (0, 165, 255), UNRELIABLE: (0, 0, 255)}
        height, width = bgr_frame.shape[:2]
        points = pose.image_px
        for start, end in CONNECTIONS:
            if not (np.isfinite(points[start]).all() and np.isfinite(points[end]).all()):
                continue
            a = tuple(np.clip(points[start].astype(int), [0, 0], [width - 1, height - 1]))
            b = tuple(np.clip(points[end].astype(int), [0, 0], [width - 1, height - 1]))
            cv2.line(bgr_frame, a, b, (245, 245, 245), 2, cv2.LINE_AA)
        for index in (11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28):
            if np.isfinite(points[index]).all():
                point = tuple(np.clip(points[index].astype(int), [0, 0], [width - 1, height - 1]))
                cv2.circle(bgr_frame, point, 5, colors[int(pose.landmark_status[index])], -1, cv2.LINE_AA)
        return bgr_frame

    def close(self):
        if not self._closed:
            self._closed = True
            self._landmarker.close()
