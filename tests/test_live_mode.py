import csv
from datetime import datetime, timezone
import json
from pathlib import Path
import tempfile
import unittest
from types import SimpleNamespace
from typing import Any, Callable
from unittest.mock import patch

import numpy as np

from aeropose.config import ANGLE_NAMES, MEASURED, UNRELIABLE
from aeropose.live.camera import CameraCapture, CameraError
from aeropose.live.live_feedback import LiveFeedback
from aeropose.live.live_processor import LivePoseProcessor
from aeropose.live.session_manager import SessionManager
from aeropose.synthetic import make_person


class FakeCapture:
    def __init__(self, opened=True, frame=None):
        self.opened = opened
        self.frame = frame
        self.released = False
        self.settings = {}

    def isOpened(self):
        return self.opened

    def set(self, key, value):
        self.settings[key] = value
        return True

    def read(self):
        if self.frame is None:
            return False, None
        return True, self.frame.copy()

    def release(self):
        self.released = True
        self.opened = False


class FakeClock:
    def __init__(self, value=10.0):
        self.value = value

    def __call__(self):
        return self.value


class FakeLandmarker:
    def __init__(self, callback: Callable[[Any, Any, int], None] | None, results):
        self.callback = callback
        self.results = list(results)
        self.timestamps = []
        self.closed = False

    def detect_async(self, image, timestamp_ms):
        self.timestamps.append(timestamp_ms)
        result = self.results.pop(0)
        if self.callback is None:
            raise AssertionError("A result callback must be configured before detection.")
        self.callback(result, image, timestamp_ms)

    def close(self):
        self.closed = True


def _landmark(x, y, z=0.0, confidence=0.99):
    return SimpleNamespace(x=x, y=y, z=z, visibility=confidence, presence=confidence)


def _result_from_person(person, width=640, height=480):
    world = [_landmark(*point, confidence=float(person.conf[index])) for index, point in enumerate(person.world)]
    image = [
        _landmark(point[0] / width, point[1] / height, confidence=float(person.conf[index]))
        for index, point in enumerate(person.img_px)
    ]
    return SimpleNamespace(pose_world_landmarks=[world], pose_landmarks=[image])


def _no_person_result():
    return SimpleNamespace(pose_world_landmarks=[], pose_landmarks=[])


def _pose_fixture(angles=None, statuses=None, confidences=None, has_person=True):
    detection = make_person(320)
    values = np.full(len(ANGLE_NAMES), 90.0)
    values[ANGLE_NAMES.index("left_elbow")] = 165.0
    values[ANGLE_NAMES.index("right_elbow")] = 165.0
    values[ANGLE_NAMES.index("left_shoulder")] = 90.0
    values[ANGLE_NAMES.index("right_shoulder")] = 90.0
    values[ANGLE_NAMES.index("left_knee")] = 130.0
    values[ANGLE_NAMES.index("right_knee")] = 130.0
    if angles:
        for name, value in angles.items():
            values[ANGLE_NAMES.index(name)] = value
    status = np.zeros(len(ANGLE_NAMES), dtype=int) if statuses is None else np.asarray(statuses, dtype=int)
    conf = np.ones(33) if confidences is None else np.asarray(confidences, dtype=float)
    return SimpleNamespace(
        timestamp_ms=10000,
        has_person=has_person,
        world=detection.world,
        confidence=conf,
        image_px=detection.img_px,
        positions=detection.world.copy(),
        landmark_status=np.zeros(33, dtype=int),
        angles=values,
        angle_status=status,
        out_of_frame=False,
        latency_ms=3.0,
        processing_fps=20.0,
    )


class CameraCaptureTests(unittest.TestCase):
    def test_start_mirror_convert_and_release(self):
        frame = np.zeros((2, 2, 3), dtype=np.uint8)
        frame[0, 0] = [10, 20, 30]
        frame[0, 1] = [40, 50, 60]
        capture = FakeCapture(frame=frame)
        with patch("aeropose.live.camera.cv2.VideoCapture", return_value=capture):
            camera = CameraCapture(width=640, height=480, mirror=True)
            camera.start()
            captured = camera.read()
            self.assertEqual(captured.bgr[0, 0].tolist(), [40, 50, 60])
            self.assertEqual(captured.rgb[0, 0].tolist(), [60, 50, 40])
            camera.stop()
        self.assertTrue(capture.released)
        self.assertFalse(camera.is_opened)

    def test_open_failure_and_disconnect_are_reported(self):
        failed_directshow = FakeCapture(opened=False)
        failed_fallback = FakeCapture(opened=False)
        with patch(
            "aeropose.live.camera.cv2.VideoCapture",
            side_effect=[failed_directshow, failed_fallback],
        ):
            camera = CameraCapture()
            with self.assertRaises(CameraError):
                camera.start()
        self.assertTrue(failed_directshow.released)
        self.assertTrue(failed_fallback.released)

        disconnected = FakeCapture(frame=None)
        with patch("aeropose.live.camera.cv2.VideoCapture", return_value=disconnected):
            camera = CameraCapture()
            camera.start()
            with self.assertRaisesRegex(CameraError, "disconnected"):
                camera.read()
        self.assertTrue(disconnected.released)


class LiveProcessorTests(unittest.TestCase):
    def test_legacy_live_command_still_resolves_reference_assessment(self):
        from aeropose.live import run_live
        from aeropose.live.reference_assessment import run_live as reference_run_live

        self.assertIs(run_live, reference_run_live)

    def test_async_pose_angles_timestamp_guard_and_no_person(self):
        person = make_person(320)
        fake = FakeLandmarker(
            callback=None,
            results=[_result_from_person(person), _no_person_result()],
        )
        fake.callback = lambda result, image, ts: processor._on_result(result, image, ts)
        clock = FakeClock(10.0)
        with tempfile.TemporaryDirectory() as temp:
            model_path = Path(temp) / "model.task"
            model_path.write_bytes(b"test")
            with patch(
                "aeropose.live.live_processor.vision.PoseLandmarker.create_from_options",
                return_value=fake,
            ):
                processor = LivePoseProcessor(model_path=model_path, clock=clock)
                first = processor.submit(np.zeros((480, 640, 3), dtype=np.uint8), 10000)
                self.assertEqual(first, 10000)
                pose = processor.poll_latest(now_ms=10000)
                assert pose is not None
                self.assertTrue(pose.has_person)
                self.assertTrue(np.isfinite(pose.angles).any())
                self.assertGreaterEqual(pose.latency_ms, 0)
                drawn = processor.draw_skeleton(np.zeros((480, 640, 3), dtype=np.uint8), pose)
                self.assertGreater(int(drawn.sum()), 0)

                second = processor.submit(np.zeros((480, 640, 3), dtype=np.uint8), 10000)
                self.assertEqual(second, 10001)
                self.assertEqual(fake.timestamps, [10000, 10001])
                missing = processor.poll_latest(now_ms=10001)
                assert missing is not None
                self.assertFalse(missing.has_person)
                self.assertFalse(np.any(missing.angle_status == MEASURED))
                processor.close()
        self.assertTrue(fake.closed)

    def test_partial_out_of_frame_pose_is_detected(self):
        result = _result_from_person(make_person(320))
        result.pose_landmarks[0][11].x = -0.1
        fake = FakeLandmarker(callback=None, results=[result])
        clock = FakeClock(10.0)
        with tempfile.TemporaryDirectory() as temp:
            model_path = Path(temp) / "model.task"
            model_path.write_bytes(b"test")
            with patch(
                "aeropose.live.live_processor.vision.PoseLandmarker.create_from_options",
                return_value=fake,
            ):
                processor = LivePoseProcessor(model_path=model_path, clock=clock)
                fake.callback = processor._on_result
                processor.submit(np.zeros((480, 640, 3), dtype=np.uint8), 10000)
                pose = processor.poll_latest(now_ms=10000)
                assert pose is not None
                self.assertTrue(pose.out_of_frame)
                processor.close()

    def test_missing_model_and_stale_result(self):
        with self.assertRaises(FileNotFoundError):
            LivePoseProcessor(model_path="missing_live_pose.task")
        person = make_person(320)
        fake = FakeLandmarker(callback=None, results=[_result_from_person(person)])
        clock = FakeClock(10.0)
        with tempfile.TemporaryDirectory() as temp:
            model_path = Path(temp) / "model.task"
            model_path.write_bytes(b"test")
            with patch(
                "aeropose.live.live_processor.vision.PoseLandmarker.create_from_options",
                return_value=fake,
            ):
                processor = LivePoseProcessor(model_path=model_path, clock=clock)
                fake.callback = processor._on_result
                processor.submit(np.zeros((480, 640, 3), dtype=np.uint8), 10000)
                self.assertIsNone(processor.poll_latest(now_ms=11001))
                processor.close()


class LiveFeedbackTests(unittest.TestCase):
    def test_confidence_gating_and_weighted_score(self):
        engine = LiveFeedback("Warrior II")
        good = engine.update(_pose_fixture(), now=0.0)
        self.assertEqual(good["score"], 100.0)
        self.assertEqual(good["status"], "green")
        self.assertEqual(good["valid_joint_count"], good["total_joint_count"])

        weighted = LiveFeedback("Warrior II").update(
            _pose_fixture(angles={"left_elbow": 125}),
            now=0.0,
        )
        self.assertAlmostEqual(weighted["score"], 100 * 4.6 / 5.6, places=1)

        statuses = np.full(len(ANGLE_NAMES), UNRELIABLE)
        statuses[:2] = MEASURED
        confidence = np.zeros(33)
        partial = engine.update(
            _pose_fixture(statuses=statuses, confidences=confidence),
            now=0.1,
        )
        self.assertIsNone(partial["score"])
        self.assertEqual(partial["valid_joint_count"], 0)
        self.assertEqual(partial["status"], "grey")
        self.assertEqual(partial["hold"]["status"], "paused_low_confidence")
        self.assertEqual(partial["joint_angles"], {})

    def test_correction_persistence_clear_cooldown_and_priority_limit(self):
        engine = LiveFeedback("Warrior II")
        bad_pose = _pose_fixture(angles={"left_elbow": 100, "right_elbow": 100, "left_knee": 40})
        results = [engine.update(bad_pose, now=index * 0.1) for index in range(4)]
        self.assertEqual(results[-1]["new_corrections"], [
            "Extend your left arm",
            "Extend your right arm",
            "Adjust your left knee bend",
        ])
        self.assertLessEqual(len(results[-1]["feedback"]), 2)
        self.assertEqual(results[0]["new_corrections"], [])
        self.assertEqual(engine.update(bad_pose, now=0.4)["new_corrections"], [])

        corrected = _pose_fixture()
        result = engine.update(corrected, now=0.4)
        for index in range(5, 12):
            result = engine.update(corrected, now=index * 0.1)
        self.assertEqual(result["feedback"], [])

        result = engine.update(bad_pose, now=1.2)
        for index in range(13, 16):
            result = engine.update(bad_pose, now=index * 0.1)
        self.assertEqual(result["new_corrections"], [])
        result = engine.update(bad_pose, now=1.6)
        self.assertEqual(result["new_corrections"], [])
        result = engine.update(bad_pose, now=10.0)
        self.assertTrue(result["new_corrections"])

    def test_correction_persistence_requires_consecutive_bad_frames(self):
        engine = LiveFeedback("Warrior II")
        engine.settings["feedback"]["persistence_frames"] = 3
        engine.settings["feedback"]["smoothing_alpha"] = 1.0
        bad_pose = _pose_fixture(angles={"left_elbow": 100})
        good_pose = _pose_fixture()

        engine.update(bad_pose, now=0.0)
        engine.update(bad_pose, now=0.1)
        self.assertEqual(engine.update(good_pose, now=0.2)["new_corrections"], [])
        engine.update(bad_pose, now=0.3)
        engine.update(bad_pose, now=0.4)
        result = engine.update(bad_pose, now=0.5)
        self.assertEqual(result["new_corrections"], ["Extend your left arm"])

    def test_hold_target_progress_pause_and_completion(self):
        engine = LiveFeedback("Warrior II", hold_target_seconds=30)
        good = _pose_fixture()
        result = engine.update(good, now=0.0)
        for second in range(1, 32):
            result = engine.update(good, now=float(second))
        self.assertEqual(result["hold"]["status"], "complete")
        self.assertGreaterEqual(result["hold"]["current_seconds"], 30.0)
        longest = result["hold"]["longest_seconds"]

        low_confidence = np.zeros(33)
        paused = engine.update(
            _pose_fixture(confidences=low_confidence),
            now=33.0,
        )
        self.assertEqual(paused["hold"]["status"], "paused_low_confidence")
        self.assertEqual(paused["hold"]["longest_seconds"], longest)

    def test_example_rules_are_loaded_for_all_supported_asanas(self):
        for asana in (
            "Warrior II",
            "Tree Pose",
            "Downward-Facing Dog",
            "Cobra Pose",
            "Triangle Pose",
        ):
            self.assertTrue(LiveFeedback(asana).config["notice"].startswith("Example geometric"))


class SessionManagerTests(unittest.TestCase):
    def test_summary_and_json_csv_export_never_include_video(self):
        clock = FakeClock()
        wall = lambda: datetime(2026, 12, 8, tzinfo=timezone.utc)
        session = SessionManager(clock=clock, wall_clock=wall)
        session.start("Tree Pose")
        session.record({
            "score": 80,
            "new_corrections": ["Raise your arm"],
            "hold": {"longest_seconds": 5},
        })
        clock.value = 10.0
        session.record({
            "score": 90,
            "new_corrections": ["Raise your arm", "Straighten your knee"],
            "hold": {"longest_seconds": 8},
        })
        summary = session.end()
        self.assertEqual(summary["average_score"], 85.0)
        self.assertEqual(summary["best_score"], 90.0)
        self.assertEqual(summary["correction_count"], 3)
        self.assertEqual(summary["longest_hold_seconds"], 8.0)
        self.assertFalse(summary["video_recorded"])

        with tempfile.TemporaryDirectory() as temp:
            json_path = session.export_json(Path(temp) / "nested" / "session.json")
            csv_path = session.export_csv(Path(temp) / "session.csv")
            data = json.loads(json_path.read_text(encoding="utf-8"))
            self.assertFalse(data["video_recorded"])
            with csv_path.open(encoding="utf-8", newline="") as fh:
                row = next(csv.DictReader(fh))
            self.assertEqual(row["selected_asana"], "Tree Pose")


if __name__ == "__main__":
    unittest.main()
