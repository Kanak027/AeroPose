"""In-memory session metrics and optional JSON/CSV summary export."""

from collections import Counter
from datetime import datetime, timezone
import csv
import json
from pathlib import Path
import time
import uuid


class SessionManager:
    def __init__(self, clock=time.monotonic, wall_clock=None):
        self._clock = clock
        self._wall_clock = wall_clock or (lambda: datetime.now(timezone.utc))
        self._session_id = None
        self._started_at = None
        self._started_wall = None
        self._ended_at = None
        self._asana = None
        self._scores = []
        self._corrections = Counter()
        self._correction_count = 0
        self._longest_hold_seconds = 0.0
        self._last_feedback = None

    def start(self, asana):
        self._session_id = uuid.uuid4().hex[:12]
        self._started_at = self._clock()
        self._started_wall = self._wall_clock()
        self._ended_at = None
        self._asana = asana
        self._scores = []
        self._corrections.clear()
        self._correction_count = 0
        self._longest_hold_seconds = 0.0
        self._last_feedback = None

    def select_asana(self, asana):
        self._require_started()
        self._asana = asana

    def record(self, feedback):
        self._require_started()
        self._last_feedback = feedback
        score = feedback.get("score")
        if score is not None:
            self._scores.append(float(score))
        corrections = feedback.get("new_corrections", [])
        self._correction_count += len(corrections)
        self._corrections.update(corrections)
        hold = feedback.get("hold", {})
        self._longest_hold_seconds = max(
            self._longest_hold_seconds,
            float(hold.get("longest_seconds", 0.0)),
        )

    def _require_started(self):
        if self._started_at is None:
            raise RuntimeError("Start a live session before recording or exporting its summary.")

    def end(self):
        self._require_started()
        if self._ended_at is None:
            self._ended_at = self._clock()
        return self.summary()

    def summary(self):
        self._require_started()
        started_wall = self._started_wall
        if started_wall is None:
            raise RuntimeError("Start a live session before recording or exporting its summary.")
        now = self._ended_at if self._ended_at is not None else self._clock()
        duration = max(0.0, now - self._started_at)
        scores = self._scores
        return {
            "session_id": self._session_id,
            "started_at": started_wall.isoformat(),
            "duration_seconds": round(duration, 1),
            "selected_asana": self._asana,
            "average_score": round(sum(scores) / len(scores), 1) if scores else None,
            "best_score": round(max(scores), 1) if scores else None,
            "scored_samples": len(scores),
            "correction_count": self._correction_count,
            "longest_hold_seconds": round(self._longest_hold_seconds, 1),
            "top_corrections": [
                {"message": message, "count": count}
                for message, count in self._corrections.most_common(5)
            ],
            "video_recorded": False,
        }

    @staticmethod
    def _prepare_path(path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        return path

    def export_json(self, path):
        summary = self.summary()
        output = self._prepare_path(path)
        output.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        return output

    def export_csv(self, path):
        summary = self.summary()
        output = self._prepare_path(path)
        with output.open("w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=list(summary))
            writer.writeheader()
            writer.writerow({
                **summary,
                "top_corrections": json.dumps(summary["top_corrections"]),
            })
        return output
