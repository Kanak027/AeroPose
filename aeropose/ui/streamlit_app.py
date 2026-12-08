"""Streamlit interface for manual-asana Live Yoga Mode."""

import os
from pathlib import Path
import time

import cv2
import pandas as pd
import streamlit as st

PROJECT_DIR = Path(__file__).resolve().parents[2]
os.chdir(PROJECT_DIR)

from aeropose.live.camera import CameraCapture
from aeropose.live.live_feedback import LiveFeedback
from aeropose.live.live_processor import LivePoseProcessor
from aeropose.live.session_manager import SessionManager

ASANAS = [
    "Warrior II",
    "Tree Pose",
    "Downward-Facing Dog",
    "Cobra Pose",
    "Triangle Pose",
]
STATUS = {
    "green": ("🟢", "Good geometric match"),
    "yellow": ("🟡", "Moderate geometric match"),
    "red": ("🔴", "Adjust posture"),
    "grey": ("⚪", "Waiting for reliable landmarks"),
}

st.set_page_config(page_title="AeroPose Live Yoga Mode", layout="wide")
st.title("AeroPose")
st.subheader("Live Yoga Mode")
st.caption("Single-person webcam feedback. No webcam video is saved.")

for key, default in {
    "live_running": False,
    "live_camera": None,
    "live_processor": None,
    "live_feedback": None,
    "live_session": None,
    "live_summary": None,
    "live_active_asana": None,
    "live_last_pose": None,
    "live_last_feedback": None,
    "live_target_seconds": 30,
}.items():
    if key not in st.session_state:
        st.session_state[key] = default

st.caption("Camera status: " + ("Active" if st.session_state.live_running else "Stopped"))


def _release_resources(end_session):
    session = st.session_state.live_session
    if end_session and session is not None:
        try:
            st.session_state.live_summary = session.end()
        except RuntimeError:
            st.session_state.live_summary = None
    camera, processor = st.session_state.live_camera, st.session_state.live_processor
    st.session_state.live_camera = None
    st.session_state.live_processor = None
    st.session_state.live_running = False
    st.session_state.live_last_pose = None
    try:
        if camera is not None:
            camera.stop()
    finally:
        if processor is not None:
            processor.close()


def _start_session(asana, hold_target):
    camera = CameraCapture(camera_index=0, width=640, height=480, mirror=True)
    camera.start()
    processor = None
    try:
        processor = LivePoseProcessor()
        feedback = LiveFeedback(asana, hold_target_seconds=hold_target)
        session = SessionManager()
        session.start(asana)
    except Exception:
        camera.stop()
        if processor is not None:
            processor.close()
        raise
    st.session_state.live_camera = camera
    st.session_state.live_processor = processor
    st.session_state.live_feedback = feedback
    st.session_state.live_session = session
    st.session_state.live_summary = None
    st.session_state.live_active_asana = asana
    st.session_state.live_target_seconds = hold_target
    st.session_state.live_last_pose = None
    st.session_state.live_last_feedback = None
    st.session_state.live_running = True


def _summary_view(summary):
    if not summary:
        return
    st.subheader("Session summary")
    columns = st.columns(4)
    columns[0].metric("Duration", f"{summary['duration_seconds']:.1f} s")
    columns[1].metric(
        "Average score",
        "N/A" if summary["average_score"] is None else f"{summary['average_score']:.1f}/100",
    )
    columns[2].metric(
        "Best score",
        "N/A" if summary["best_score"] is None else f"{summary['best_score']:.1f}/100",
    )
    columns[3].metric("Longest hold", f"{summary['longest_hold_seconds']:.1f} s")
    st.write(f"Corrections triggered: {summary['correction_count']}")
    if summary["top_corrections"]:
        st.dataframe(pd.DataFrame(summary["top_corrections"]), hide_index=True)


asana_col, hold_col, control_col = st.columns([2, 1, 1])
selected_asana = asana_col.selectbox("Select asana", ASANAS, key="live_asana_selector")
hold_target = hold_col.selectbox("Hold target", [30, 60], key="live_hold_target_selector")
if st.session_state.live_running:
    if selected_asana != st.session_state.live_active_asana:
        st.session_state.live_feedback.select_asana(selected_asana)
        st.session_state.live_session.select_asana(selected_asana)
        st.session_state.live_active_asana = selected_asana
    if hold_target != st.session_state.live_target_seconds:
        st.session_state.live_feedback.set_hold_target(hold_target)
        st.session_state.live_target_seconds = hold_target
    if control_col.button("Stop camera", type="secondary"):
        _release_resources(end_session=True)
        st.rerun()
else:
    if control_col.button("Start camera", type="primary"):
        try:
            _start_session(selected_asana, hold_target)
            st.rerun()
        except Exception as exc:
            st.error(f"Could not start Live Yoga Mode: {exc}")

st.info(
    "Scores are geometric similarity to configurable example pose ranges, not medical-safety "
    "scores or a measure of instructor proficiency. Example ranges require instructor validation."
)


@st.fragment(run_every=0.05)
def live_panel():
    if not st.session_state.live_running:
        return
    camera = st.session_state.live_camera
    processor = st.session_state.live_processor
    feedback_engine = st.session_state.live_feedback
    session = st.session_state.live_session
    try:
        captured = camera.read()
        processor.submit(captured.rgb, int(captured.captured_at * 1000))
        pose = processor.poll_latest()
        if pose is not None:
            st.session_state.live_last_pose = pose
            result = feedback_engine.update(pose, now=captured.captured_at)
            st.session_state.live_last_feedback = result
            session.record(result)
        else:
            result = st.session_state.live_last_feedback
        pose_for_display = st.session_state.live_last_pose
        if pose_for_display is not None:
            age_ms = int(time.monotonic() * 1000) - pose_for_display.timestamp_ms
            if age_ms > 1000:
                pose_for_display = None
        display_frame = captured.bgr.copy()
        LivePoseProcessor.draw_skeleton(display_frame, pose_for_display)
        left, right = st.columns([1.5, 1])
        with left:
            st.image(
                cv2.cvtColor(display_frame, cv2.COLOR_BGR2RGB),
                channels="RGB",
                use_container_width=True,
            )
            st.caption(
                "Camera: active · mirrored · 640×480 requested · "
                f"processing {pose.processing_fps:.1f} FPS / {pose.latency_ms:.0f} ms latency"
                if pose is not None
                else "Camera: active · waiting for a fresh MediaPipe result"
            )
        with right:
            if result is None:
                st.metric("Geometric pose score", "—")
                st.write("Tracking: waiting for the first pose result")
                st.write("Corrections: none yet")
                st.write("Hold: paused until reliable landmarks are available")
            else:
                icon, label = STATUS[result["status"]]
                score_value = "—" if result["score"] is None else f"{result['score']:.1f}/100"
                st.metric("Geometric pose score", score_value, f"{icon} {label}")
                if not result["has_reliable_pose"]:
                    tracking = "Low confidence or no person detected"
                elif pose_for_display is not None and pose_for_display.out_of_frame:
                    tracking = "Person detected · some landmarks out of frame"
                else:
                    tracking = "Person detected · single-person mode"
                st.write(f"Tracking: {tracking}")
                st.write(f"Reliable joints: {result['valid_joint_count']}/{result['total_joint_count']}")
                st.markdown("**Priority feedback (maximum 2)**")
                if result["feedback"]:
                    for item in result["feedback"]:
                        st.write(f"{item['message']} · {item['severity']}")
                elif result["has_reliable_pose"]:
                    st.write("No persistent correction currently active.")
                else:
                    st.write("Waiting for enough visible, high-confidence joints.")
                hold = result["hold"]
                st.markdown("**Pose hold**")
                st.write(
                    f"{hold['current_seconds']:.1f} / {hold['target_seconds']} s · "
                    f"{hold['status'].replace('_', ' ')}"
                )
                st.write(f"Longest continuous hold: {hold['longest_seconds']:.1f} s")
                angles = []
                if pose_for_display is not None:
                    from aeropose.config import ANGLE_NAMES

                    for name in ANGLE_NAMES:
                        usable = name in result["joint_angles"]
                        angles.append({
                            "Joint": name.replace("_", " "),
                            "Angle": (
                                f"{result['joint_angles'][name]:.1f}°" if usable else "—"
                            ),
                            "Score": result["joint_scores"].get(name, "—"),
                        })
                with st.expander("Joint angles and scores"):
                    st.dataframe(pd.DataFrame(angles), hide_index=True, use_container_width=True)
        st.caption(
            "The webcam stream is processed locally and is not recorded. Press Stop camera before "
            "closing this page to release the webcam."
        )
        current_summary = session.summary()
        st.markdown("### Session statistics")
        stat_columns = st.columns(4)
        stat_columns[0].metric("Duration", f"{current_summary['duration_seconds']:.1f} s")
        stat_columns[1].metric(
            "Average score",
            "N/A" if current_summary["average_score"] is None else f"{current_summary['average_score']:.1f}/100",
        )
        stat_columns[2].metric(
            "Best score",
            "N/A" if current_summary["best_score"] is None else f"{current_summary['best_score']:.1f}/100",
        )
        stat_columns[3].metric("Corrections", current_summary["correction_count"])
    except Exception as exc:
        _release_resources(end_session=True)
        st.error(f"Live Yoga Mode stopped: {exc}")


if st.session_state.live_running:
    live_panel()
elif st.session_state.live_summary:
    _summary_view(st.session_state.live_summary)

if st.session_state.live_session is not None and not st.session_state.live_running:
    with st.expander("Export session summary"):
        summary = st.session_state.live_session.summary()
        session_id = summary["session_id"]
        if st.button("Save JSON locally", key="live_export_json"):
            path = st.session_state.live_session.export_json(
                PROJECT_DIR / "session_exports" / f"live_session_{session_id}.json"
            )
            st.success(f"Saved {path}")
        if st.button("Save CSV locally", key="live_export_csv"):
            path = st.session_state.live_session.export_csv(
                PROJECT_DIR / "session_exports" / f"live_session_{session_id}.csv"
            )
            st.success(f"Saved {path}")
