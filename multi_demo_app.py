"""Multi-person demo page (like the YogNet demo video).  Run:  streamlit run multi_demo_app.py"""
import os
import tempfile
from pathlib import Path
import pandas as pd
import streamlit as st

PROJECT_DIR = Path(__file__).resolve().parent
os.chdir(PROJECT_DIR)

from aeropose.config import Config                                  # noqa: E402
from aeropose.multi_pose import MultiPoseExtractor                  # noqa: E402
from aeropose.multi import MultiPersonAssessor, process_video       # noqa: E402

MODEL = PROJECT_DIR / "models" / "asana_clf.joblib"
ASANAS = ["Adhomukhasvanasana", "Ardhachakrasana", "Bhujangasana", "Dhanurasana", "Marjariasana", "Padahastasana",
          "Padmasana", "Pawanmuktasana", "Phalakasana", "Sarvangasana", "Sashankasana", "Setubandhasana", "Shavasana",
          "Tadasana", "Trikonasana", "Ustrasana", "Vakrasana", "Virbhadrasana 1", "Virbhadrasana 2", "Vrikshasana"]

st.set_page_config(page_title="AeroPose multi-person", layout="centered")
st.title("Multi-person yoga posture correction")
st.caption("Upload a video with one or more people. Each person gets a box, an asana label and posture corrections.")

mode_opts = ["Fixed asana (everyone does the same pose)"] + (["Auto-detect asana (trained model found)"] if MODEL.exists() else [])
mode = st.radio("Asana", mode_opts)
asana = st.selectbox("Which asana?", ASANAS, index=13) if mode.startswith("Fixed") else None
if not MODEL.exists():
    st.info("Auto-detection needs models/asana_clf.joblib (train it with tools/train_asana_classifier.py).")
stride = st.slider("Frame stride (higher = faster)", 1, 6, 2)
max_people = st.slider("Max people", 1, 6, 4)
up = st.file_uploader("Video", type=["mp4", "mov", "avi", "mkv"])

if st.button("Process video", type="primary") and up:
    with tempfile.NamedTemporaryFile(delete=False, suffix=Path(up.name).suffix) as f:
        f.write(up.getvalue()); src = f.name
    out = src + "_annotated.mp4"
    cfg = Config()
    bar = st.progress(0.0, text="Processing...")
    try:
        ext = MultiPoseExtractor(None, cfg, max_people=max_people)
        factory = lambda fps: MultiPersonAssessor(ext, cfg, asana=asana, clf_path=str(MODEL), fps=fps)
        info = process_video(src, out, factory, stride, progress_cb=lambda p: bar.progress(p, text="Processing..."))
    except Exception as e:
        st.error(f"Processing failed: {e}")
        st.stop()
    finally:
        bar.empty()
    st.video(out)
    with open(out, "rb") as fh:
        st.download_button("Download annotated video", fh.read(), file_name="aeropose_annotated.mp4", mime="video/mp4")
    st.caption(f"Processed {info['frames']} frames at about {info['processing_fps']:.1f} frames/s of analysis.")
    st.subheader("Per-person summary")
    if not info["people"]:
        st.warning("No person was tracked long enough. Make sure the whole body is visible.")
    for p in info["people"]:
        st.markdown(f"**Person {p['person']}** - {p['asana'] or 'asana unknown'} "
                    f"({100 * p['asana_share']:.0f}% of frames), {p['frames']} frames")
        if p["issues"]:
            st.dataframe(pd.DataFrame(p["issues"]), hide_index=True)
        else:
            st.write("No persistent corrections (or no rules exist for this asana yet).")
