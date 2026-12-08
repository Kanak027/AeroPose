"""Confidence-aware live posture scoring, correction persistence, and pose holds."""

import json
import math
from pathlib import Path
import time

import numpy as np

from ..config import ANGLE_DEFS, ANGLE_NAMES, MEASURED
from ..rules import RuleEngine, measurements

DEFAULT_RULES = Path(__file__).resolve().parents[1] / "config" / "live_pose_rules.json"


class LiveFeedback:
    def __init__(self, asana, rules_path=DEFAULT_RULES, hold_target_seconds=30, clock=time.monotonic):
        self.rules_path = Path(rules_path)
        with self.rules_path.open(encoding="utf-8") as fh:
            self.config = json.load(fh)
        self.asanas = self.config["asanas"]
        if asana not in self.asanas:
            raise ValueError(f"Unsupported live asana: {asana}")
        settings = self.config["settings"]
        self.settings = settings
        hold_options = settings["hold"]["target_options_seconds"]
        if hold_target_seconds not in hold_options:
            raise ValueError(f"Hold target must be one of {hold_options} seconds.")
        self._clock = clock
        self._engine = RuleEngine(
            seed_path=str(self.rules_path),
            calibrated_path=str(self.rules_path) + ".calibrated",
        )
        self.asana = asana
        self.hold_target_seconds = int(hold_target_seconds)
        self._smoothed_angles = {}
        self._feedback_states = {}
        self._last_update_at = None
        self.current_hold_seconds = 0.0
        self.longest_hold_seconds = 0.0

    def select_asana(self, asana):
        if asana not in self.asanas:
            raise ValueError(f"Unsupported live asana: {asana}")
        if asana != self.asana:
            self.asana = asana
            self._smoothed_angles.clear()
            self._feedback_states.clear()
            self.current_hold_seconds = 0.0
            self._last_update_at = None

    def set_hold_target(self, seconds):
        options = self.settings["hold"]["target_options_seconds"]
        if seconds not in options:
            raise ValueError(f"Hold target must be one of {options} seconds.")
        self.hold_target_seconds = int(seconds)

    def _smooth(self, pose):
        alpha = float(self.settings["feedback"]["smoothing_alpha"])
        angles = np.asarray(pose.angles, dtype=float)
        statuses = np.asarray(pose.angle_status, dtype=int)
        confidence = np.asarray(pose.confidence, dtype=float)
        smoothed = np.full(len(ANGLE_NAMES), np.nan)
        valid = np.zeros(len(ANGLE_NAMES), dtype=bool)
        for index, name in enumerate(ANGLE_NAMES):
            landmark_ids = ANGLE_DEFS[name]
            measured = (
                statuses[index] == MEASURED
                and np.isfinite(angles[index])
                and np.all(np.isfinite(confidence[list(landmark_ids)]))
                and np.all(confidence[list(landmark_ids)] >= self.settings.get("minimum_landmark_confidence", 0.5))
            )
            if not measured:
                continue
            previous = self._smoothed_angles.get(name)
            value = float(angles[index]) if previous is None else alpha * angles[index] + (1 - alpha) * previous
            self._smoothed_angles[name] = value
            smoothed[index] = value
            valid[index] = True
        return smoothed, valid

    def _score(self, theta, valid):
        checks = self.asanas[self.asana]["checks"]
        joint_scores, weighted = {}, []
        valid_features = set()
        for check in checks:
            feature = check["feature"]
            if feature not in ANGLE_NAMES:
                continue
            index = ANGLE_NAMES.index(feature)
            if not valid[index]:
                continue
            value = theta[index]
            deviation = max(float(check["lo"]) - value, 0.0, value - float(check["hi"]))
            tolerance = max(float(check.get("tolerance_deg", 30.0)), 1e-6)
            score = float(np.clip(100.0 * (1.0 - deviation / tolerance), 0.0, 100.0))
            weight = max(float(check.get("weight", 1.0)), 0.0)
            joint_scores[feature] = score
            valid_features.add(feature)
            if weight:
                weighted.append((score, weight))
        coverage = len(valid_features) / max(1, len({c["feature"] for c in checks}))
        minimum = float(self.settings.get("minimum_joint_coverage", 0.5))
        total_weight = sum(weight for _, weight in weighted)
        overall = (
            sum(score * weight for score, weight in weighted) / total_weight
            if coverage >= minimum and total_weight > 0 else None
        )
        return overall, joint_scores, coverage, valid_features

    def _update_feedback(self, issues, valid_features, now):
        settings = self.settings["feedback"]
        persistence = max(1, int(settings["persistence_frames"]))
        clear_frames = max(1, int(settings["clear_frames"]))
        cooldown = float(settings["cooldown_seconds"])
        issue_by_message = {issue.msg: issue for issue in issues}
        newly_triggered = []

        for message, issue in issue_by_message.items():
            state = self._feedback_states.setdefault(
                message,
                {"issue": issue, "seen": 0, "clear": 0, "active": False, "last_emitted": -math.inf},
            )
            state["issue"] = issue
            state["seen"] += 1
            state["clear"] = 0
            if (
                not state["active"]
                and state["seen"] >= persistence
                and now - state["last_emitted"] >= cooldown
            ):
                state["active"] = True
                state["last_emitted"] = now
                newly_triggered.append(message)

        for message, state in list(self._feedback_states.items()):
            if message in issue_by_message:
                continue
            if state["issue"].feature not in valid_features:
                continue
            if not state["active"]:
                state["seen"] = 0
                state["clear"] = 0
                continue
            state["clear"] += 1
            if state["clear"] >= clear_frames:
                state["active"] = False
                state["seen"] = 0
                state["clear"] = 0

        order = {"major": 0, "moderate": 1, "minor": 2}
        active = []
        for message, state in self._feedback_states.items():
            if not state["active"]:
                continue
            issue = state["issue"]
            range_config = next(
                (c for c in self.asanas[self.asana]["checks"] if c["feature"] == issue.feature),
                {},
            )
            tolerance = max(float(range_config.get("tolerance_deg", 30.0)), 1e-6)
            priority = abs(issue.value - issue.bound) / tolerance
            severity = "major" if priority >= 1.0 else "moderate" if priority >= 0.5 else "minor"
            active.append((order[severity], -priority, message, severity, issue.feature))
        active.sort()
        max_items = min(2, max(0, int(settings["max_visible"])))
        visible = [
            {"message": msg, "severity": severity, "joint": feature}
            for _, _, msg, severity, feature in active[:max_items]
        ]
        return visible, newly_triggered, set(issue_by_message)

    def _update_hold(self, score, coverage, has_reliable_pose, has_current_issue, now):
        hold = self.settings["hold"]
        delta = 0.0 if self._last_update_at is None else min(max(now - self._last_update_at, 0.0), 1.0)
        self._last_update_at = now
        if not has_reliable_pose or score is None:
            status = "paused_low_confidence" if hold.get("pause_on_low_confidence", True) else "waiting"
        elif score >= float(hold["alignment_score_min"]) and not has_current_issue:
            self.current_hold_seconds += delta
            self.longest_hold_seconds = max(self.longest_hold_seconds, self.current_hold_seconds)
            status = "complete" if self.current_hold_seconds >= self.hold_target_seconds else "holding"
        else:
            if hold.get("bad_posture_action", "pause") == "reset":
                self.current_hold_seconds = 0.0
            status = "paused_bad_posture"
        return {
            "status": status,
            "current_seconds": round(self.current_hold_seconds, 1),
            "longest_seconds": round(self.longest_hold_seconds, 1),
            "target_seconds": self.hold_target_seconds,
            "coverage": round(coverage, 2),
        }

    def update(self, pose, now=None):
        now = self._clock() if now is None else float(now)
        theta, valid = self._smooth(pose)
        overall, joint_scores, coverage, valid_features = self._score(theta, valid)
        rules_theta = theta.copy()
        rule_values = measurements(
            rules_theta,
            np.asarray(pose.angle_status),
            pose.positions,
            pose.landmark_status,
            pose.image_px,
        )
        issues = self._engine.check(self.asana, rule_values) if pose.has_person else []
        feedback, newly_triggered, issue_messages = self._update_feedback(issues, valid_features, now)
        hold_coverage = float(self.settings.get(
            "hold_minimum_joint_coverage",
            self.settings.get("minimum_joint_coverage", 0.5),
        ))
        has_reliable_pose = bool(valid.any() and pose.has_person and coverage >= hold_coverage)
        hold = self._update_hold(
            overall,
            coverage,
            has_reliable_pose,
            bool(issue_messages),
            now,
        )
        bands = self.settings["score_bands"]
        if overall is None:
            status = "grey"
        elif overall >= float(bands["green_min"]):
            status = "green"
        elif overall >= float(bands["yellow_min"]):
            status = "yellow"
        else:
            status = "red"
        return {
            "asana": self.asana,
            "score": None if overall is None else round(float(overall), 1),
            "joint_angles": {
                name: round(float(theta[index]), 1)
                for index, name in enumerate(ANGLE_NAMES)
                if valid[index] and name in joint_scores
            },
            "joint_scores": {name: round(value, 1) for name, value in joint_scores.items()},
            "valid_joint_count": len(joint_scores),
            "total_joint_count": len({c["feature"] for c in self.asanas[self.asana]["checks"]}),
            "coverage": round(coverage, 2),
            "status": status,
            "feedback": feedback,
            "new_corrections": newly_triggered,
            "hold": hold,
            "has_reliable_pose": has_reliable_pose,
            "notice": self.config["notice"],
        }
