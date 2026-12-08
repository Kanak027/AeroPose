"""Streamlit demo. Run:  streamlit run app.py   (calls the package directly - no subprocess, no hard-coded venv path)."""
import hashlib, os, tempfile
import pandas as pd
import streamlit as st
from aeropose.config import Config
from aeropose.pose_extractor import extract_video
from aeropose.pipeline import landmarks_to_features, coverage_report
from aeropose.scoring import assess
from aeropose import db

st.set_page_config(page_title="AeroPose Demo", layout="centered")
st.title("AeroPose Yoga Assessment Demo")
st.caption("Upload a correct reference video and a learner video recorded from the SAME camera view.")

cfg = Config()
stride = st.sidebar.slider("Frame stride (higher = faster)", 1, 6, 3)
exercise = st.sidebar.text_input("Exercise name", "tadasana")
user = st.sidebar.text_input("User", "demo")
ref_file = st.file_uploader("Reference video (correct pose)", type=["mp4", "mov", "avi"])
test_file = st.file_uploader("Learner video", type=["mp4", "mov", "avi"])

if "cache" not in st.session_state:
    st.session_state.cache = {}


def features_for(upload, label):
    """Extract landmarks + angles once per (file, stride); reuse on later clicks."""
    data = upload.getvalue()
    key = (hashlib.md5(data).hexdigest(), stride)
    if key in st.session_state.cache:
        return st.session_state.cache[key]
    suffix = os.path.splitext(upload.name)[1]
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as f:
        f.write(data); path = f.name
    bar = st.progress(0.0, text=f"Extracting pose: {label}")
    try:
        d = extract_video(path, stride, cfg, progress=False, progress_cb=lambda p: bar.progress(p, text=f"Extracting pose: {label}"))
    finally:
        bar.empty(); os.unlink(path)
    feats = landmarks_to_features(d["world"], d["conf"], d["fps"], cfg)
    st.session_state.cache[key] = feats
    return feats


if st.button("Run Assessment", type="primary") and ref_file and test_file:
    ref = features_for(ref_file, "reference")
    usr = features_for(test_file, "learner")

    cov = coverage_report(ref)
    poor = [k for k, v in cov.items() if v < 0.8]
    if poor:
        st.warning("These joints are poorly visible in the REFERENCE and cannot be scored reliably: "
                   + ", ".join(poor) + ". Re-record from a front/45-degree view where they are visible.")

    rep = assess(usr["theta"], usr["status"], ref["theta"], ref["status"], cfg)
    n, N = rep["joints_scored"], rep["joints_total"]

    c1, c2, c3 = st.columns(3)
    c1.metric("Overall score", f"{rep['overall_score']:.1f}" if rep["overall_score"] is not None else "Withheld")
    c2.metric("Joints scored", f"{n}/{N}")
    t = rep["timing"]
    c3.metric("Mode / tempo", "Static hold" if t.get("static") else f"x{t['tempo_ratio']:.2f}")
    if rep["overall_score"] is None:
        st.error(f"Only {n}/{N} joints were visible enough to score, so no overall score is shown. "
                 "Improve camera angle/lighting (whole body visible, not side-on).")

    rows = []
    for name, j in rep["joints"].items():
        if "score" in j:
            rows.append({"joint": name, "score": round(j["score"], 1), "deviation (deg)": round(j["mean_abs_dev"], 1),
                         "severity": j["severity"], "usable data %": round(100 * j["coverage"]),
                         "low-confidence %": round(100 * j["frac_predicted"])})
        else:
            rows.append({"joint": name, "score": None, "deviation (deg)": None, "severity": "withheld",
                         "usable data %": round(100 * j["coverage"]), "low-confidence %": None})
    st.subheader("Per-joint results")
    st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)

    st.subheader("Corrections")
    if rep["feedback"]:
        for f in rep["feedback"]:
            st.write(f"**[{f['severity']}]** {f['text']}")
    else:
        st.write("No corrections for the joints that could be scored.")

    db.save_session(os.path.join(os.path.dirname(os.path.abspath(__file__)), "aeropose.db"), user, exercise, rep)
