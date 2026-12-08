"""Multi-person pipeline: detect -> track -> features -> asana recognition -> rule corrections -> overlay."""
import os
import shutil
import subprocess
import time
from collections import Counter, defaultdict, deque
from dataclasses import dataclass, field
import numpy as np
import cv2
from .config import Config
from .tracker import PersonTracker
from .features import compute_features
from .asana_clf import AsanaClassifier, LabelSmoother, normalize_key
from .rules import RuleEngine, measurements
from .overlay import draw_people, draw_hud


@dataclass
class PersonResult:
    id: int
    bbox: tuple
    img_px: np.ndarray
    lstatus: np.ndarray
    asana: str = None
    asana_conf: float = 0.0
    issues: list = field(default_factory=list)
    checked: bool = False          # True if at least one rule could be evaluated


class MultiPersonAssessor:
    """One instance per video / camera stream. step() processes one frame."""

    def __init__(self, extractor, cfg=None, asana=None, clf_path=None, rules=None, fps=30.0,
                 label_window=20, issue_window=10):
        self.cfg, self.extractor = cfg or Config(), extractor
        self.fixed_asana = asana
        self.clf = AsanaClassifier.load(clf_path) if clf_path and os.path.exists(clf_path) else None
        self.rules = rules or RuleEngine()
        self.tracker = PersonTracker(self.cfg, fps)
        self.label_window, self.issue_window = label_window, issue_window
        self.smoothers, self.issue_hist = {}, defaultdict(lambda: deque(maxlen=issue_window))
        self.stats = defaultdict(lambda: {"frames": 0, "asana": Counter(), "issues": Counter(), "checked_frames": 0})
        self.last_people = []

    def _asana_for(self, tr, feat):
        if self.fixed_asana:
            return self.fixed_asana, 1.0
        if self.clf is None:
            return None, 0.0
        sm = self.smoothers.setdefault(tr.id, LabelSmoother(self.label_window))
        k, conf = sm.update(self.clf.predict_proba(feat))
        return (self.clf.classes[k], conf) if k is not None else (None, conf)

    def step(self, frame, ts_ms, dt=None):
        dets = self.extractor.process(frame, ts_ms)
        people = []
        for tr in self.tracker.update(dets, dt):
            feat = compute_features(tr.theta, tr.astatus, tr.img_px, tr.conf)
            asana, aconf = self._asana_for(tr, feat)
            issues, checked = [], False
            if asana and self.rules.has_rules(asana):
                m = measurements(tr.theta, tr.astatus, tr.pos, tr.lstatus, tr.img_px)
                found = self.rules.check(asana, m)
                self.issue_hist[tr.id].append({i.msg for i in found})
                counts = Counter(msg for s in self.issue_hist[tr.id] for msg in s)
                need = max(1, int(np.ceil(0.6 * self.issue_window)))      # shown only if it persists -> no flicker
                issues = [msg for msg, c in counts.most_common() if c >= need]
                checked = True
            st = self.stats[tr.id]
            st["frames"] += 1
            if asana:
                st["asana"][asana] += 1
            if checked:
                st["checked_frames"] += 1
                st["issues"].update(issues)
            people.append(PersonResult(tr.id, tr.bbox, tr.img_px, tr.lstatus, asana, aconf, issues, checked))
        self.last_people = people
        return people

    def draw(self, frame, people=None, fps=0.0):
        people = self.last_people if people is None else people
        draw_people(frame, people)
        return draw_hud(frame, fps, len(people))

    def summary(self):
        out = []
        for pid, st in sorted(self.stats.items()):
            if st["frames"] < 5:
                continue
            asana, n = st["asana"].most_common(1)[0] if st["asana"] else (None, 0)
            cf = max(st["checked_frames"], 1)
            out.append({"person": pid, "frames": st["frames"], "asana": asana,
                        "asana_share": round(n / st["frames"], 2) if st["frames"] else 0.0,
                        "issues": [{"message": m, "pct_of_checked_frames": round(100 * c / cf)}
                                   for m, c in st["issues"].most_common()]})
        return out


def ensure_h264(path):
    """Re-encode to H.264 so the video plays in browsers/Streamlit. Returns the path (unchanged on failure)."""
    exe = shutil.which("ffmpeg")
    if exe is None:
        try:
            import imageio_ffmpeg
            exe = imageio_ffmpeg.get_ffmpeg_exe()
        except Exception:
            return path
    tmp = path + ".h264.mp4"
    r = subprocess.run([exe, "-y", "-i", path, "-c:v", "libx264", "-pix_fmt", "yuv420p", "-an", tmp],
                       capture_output=True)
    if r.returncode == 0 and os.path.exists(tmp):
        os.replace(tmp, path)
    return path


def process_video(video_path, out_path, assessor_factory, stride=1, max_frames=None, progress_cb=None, show=False):
    """assessor_factory(fps) -> MultiPersonAssessor. Writes an annotated copy of the video at its original frame rate.
    Frames skipped by `stride` are re-drawn with the latest results so the output stays smooth."""
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise IOError(f"Cannot open {video_path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 1
    W, H = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    writer = cv2.VideoWriter(out_path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (W, H))
    asr = assessor_factory(fps)
    idx, t0, proc_fps = 0, time.time(), 0.0
    while True:
        ok, frame = cap.read()
        if not ok or (max_frames and idx >= max_frames):
            break
        if idx % stride == 0:
            asr.step(frame, 1000.0 * idx / fps, dt=stride / fps)
            proc_fps = (idx // stride + 1) / max(time.time() - t0, 1e-6)
        asr.draw(frame, fps=proc_fps)
        writer.write(frame)
        if show:
            cv2.imshow("AeroPose multi-person", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
        idx += 1
        if progress_cb and idx % 10 == 0:
            progress_cb(min(idx / total, 1.0))
    cap.release(); writer.release()
    if show:
        cv2.destroyAllWindows()
    ensure_h264(out_path)
    return {"frames": idx, "fps": fps, "processing_fps": proc_fps, "people": asr.summary()}


def run_live(assessor_factory, cam=0):
    """Webcam: press q to quit. Prints the per-person summary at the end."""
    cap = cv2.VideoCapture(cam)
    asr = assessor_factory(30.0)
    t0 = last = time.time()
    fps = 0.0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        now = time.time()
        dt = max(now - last, 1e-3); last = now
        fps = 0.9 * fps + 0.1 / dt if fps else 1.0 / dt
        asr.step(frame, (now - t0) * 1000.0, dt=dt)
        asr.draw(frame, fps=fps)
        cv2.imshow("AeroPose multi-person (q to quit)", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break
    cap.release(); cv2.destroyAllWindows()
    return asr.summary()
