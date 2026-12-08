"""Single-person OpenCV webcam capture for Live Yoga Mode."""

from dataclasses import dataclass
import time

import cv2
import numpy as np


class CameraError(RuntimeError):
    """Raised when a webcam cannot be opened or read."""


@dataclass(frozen=True)
class CameraFrame:
    bgr: np.ndarray
    rgb: np.ndarray
    captured_at: float


class CameraCapture:
    def __init__(self, camera_index=0, width=640, height=480, mirror=True):
        self.camera_index = int(camera_index)
        self.width = int(width)
        self.height = int(height)
        self.mirror = bool(mirror)
        self._capture = None

    @property
    def is_opened(self):
        return self._capture is not None and self._capture.isOpened()

    def start(self):
        if self.is_opened:
            return
        capture = cv2.VideoCapture(self.camera_index, cv2.CAP_DSHOW)
        if not capture.isOpened():
            capture.release()
            capture = cv2.VideoCapture(self.camera_index)
        if not capture.isOpened():
            capture.release()
            raise CameraError(
                f"Cannot open camera {self.camera_index}; it may be missing, busy, or blocked by Windows permissions."
            )
        capture.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
        capture.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
        self._capture = capture

    def read(self):
        capture = self._capture
        if capture is None or not capture.isOpened():
            raise CameraError("Camera is not started.")
        try:
            ok, frame = capture.read()
        except cv2.error as exc:
            self.stop()
            raise CameraError(f"Camera read failed: {exc}") from exc
        if not ok or frame is None or frame.size == 0:
            self.stop()
            raise CameraError("Camera stopped returning frames; it may have disconnected.")
        if self.mirror:
            frame = cv2.flip(frame, 1)
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        return CameraFrame(frame, rgb, time.monotonic())

    def stop(self):
        capture, self._capture = self._capture, None
        if capture is not None:
            capture.release()
