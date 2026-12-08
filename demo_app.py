"""AeroPose Streamlit demo (multi-view).  Run from the project root:   streamlit run demo_app.py

Project layout expected:
    aeropose/  models/  refs/  videos/  Yoga Postures Dataset/  aeropose.db  demo_app.py
"""
import hashlib
import os
import tempfile
from datetime import datetime
from pathlib import Path

import pandas as pd
import streamlit as st

PROJECT_DIR = Path(__file__).resolve().parent
os.chdir(PROJECT_DIR)                      # so models/pose_landmarker_full.task resolves correctly

from aeropose.config import Config, config_for_exercise      # noqa: E402
from aeropose.pose_extractor import extract_video             # noqa: E402
from aeropose.pipeline import (landmarks_to_features, coverage_report,   # noqa: E402
                               save_features, load_features)
from aeropose.scoring import assess_multi                     # noqa: E402
from aeropose.suggestions import build_suggestions            # noqa: E402
from aeropose import db                                       # noqa: E402

REFS_DIR = PROJECT_DIR / "refs"
DB_PATH = PROJECT_DIR / "aeropose.db"
VIDEO_ROOTS = [PROJECT_DIR / "videos", PROJECT_DIR / "Yoga Postures Dataset"]
VIDEO_EXT = {".mp4", ".mov", ".avi", ".mkv"}
VIEWS = ["Front", "Side (left)", "Side (right)", "45 degrees", "Back", "Other"]
REFS_DIR.mkdir(exist_ok=True)

st.set_page_config(page_title="AeroPose Demo", layout="centered")
st.title("AeroPose Yoga Assessment Demo")
st.caption("Upload one or more videos of the learner from different camera angles. Joints that one angle cannot see "
           "are taken from the angles that can, which makes the result more reliable.")

cfg = Config()
if "cache" not in st.session_state:
    st.session_state.cache = {}


# ------------------------------------------------------------------ helpers
@st.cache_data(show_spinner=False)
def list_project_videos():
    vids = []
    for root in VIDEO_ROOTS:
        if root.exists():
            vids += [p for p in root.rglob("*") if p.suffix.lower() in VIDEO_EXT]
    return sorted(vids)


def rel(p: Path) -> str:
    return str(p.relative_to(PROJECT_DIR))


def pick_videos(title, key, allow_saved_ref=False, tip=None):
    """Returns a list of source dicts: {'kind','name','label', 'file'|'path'}; label = camera view."""
    st.markdown(f"#### {title}")
    if tip:
        st.caption(tip)
    modes = ["Upload", "Choose from project folders"] + (["Saved reference (refs/*.npz)"] if allow_saved_ref else [])
    mode = st.radio("Source", modes, key=f"{key}_mode", horizontal=True, label_visibility="collapsed")
    srcs = []
    if mode == "Upload":
        files = st.file_uploader("Videos (you can select several)", type=["mp4", "mov", "avi", "mkv"],
                                 accept_multiple_files=True, key=f"{key}_up")
        srcs = [{"kind": "upload", "file": f, "name": f.name} for f in files or []]
    elif mode == "Choose from project folders":
        q = st.text_input("Filter by name (e.g. bhujangasana, right, front)", key=f"{key}_q").strip().lower()
        vids = [p for p in list_project_videos() if q in rel(p).lower()]
        sel = st.multiselect("Videos", vids, format_func=rel, key=f"{key}_sel")
        srcs = [{"kind": "path", "path": p, "name": p.name} for p in sel]
    else:
        saved = sorted(REFS_DIR.glob("*.npz"))
        if not saved:
            st.info("No saved references yet. Build one from a video and tick 'Save reference'.")
        sel = st.multiselect("Saved references", saved, format_func=lambda p: p.name, key=f"{key}_saved")
        srcs = [{"kind": "saved", "path": p, "name": p.name} for p in sel]
        if srcs:
            st.caption("References saved before the latest update should be rebuilt from their videos.")

    for i, s in enumerate(srcs):
        c1, c2 = st.columns([3, 2])
        c1.write(f"**{s['name']}**")
        s["label"] = c2.selectbox("Camera view", VIEWS, key=f"{key}_view_{i}_{s['name']}", label_visibility="collapsed")
    return srcs


def landmarks_for(src, label, stride):
    """Run MediaPipe once per (video content, stride) and cache the raw landmarks."""
    if src["kind"] == "upload":
        data = src["file"].getvalue()
        key = ("up", hashlib.md5(data).hexdigest(), stride)
        path, tmp = None, True
    else:
        p = src["path"]
        key = ("path", str(p), p.stat().st_mtime, stride)
        path, tmp = str(p), False
    if key in st.session_state.cache:
        return st.session_state.cache[key]
    if tmp:
        with tempfile.NamedTemporaryFile(delete=False, suffix=os.path.splitext(src["name"])[1]) as f:
            f.write(data)
            path = f.name
    bar = st.progress(0.0, text=f"Extracting pose: {label}")
    try:
        d = extract_video(path, stride, cfg, progress=False,
                          progress_cb=lambda p_: bar.progress(p_, text=f"Extracting pose: {label}"))
    finally:
        bar.empty()
        if tmp:
            os.unlink(path)
    st.session_state.cache[key] = d
    return d


def features_for(src, label, stride):
    """Saved reference -> load; otherwise landmarks (cached) -> Kalman -> joint angles with the CURRENT thresholds."""
    if src["kind"] == "saved":
        return load_features(src["path"])
    d = landmarks_for(src, label, stride)
    return landmarks_to_features(d["world"], d["conf"], d["fps"], cfg)


def coverage_table(feats_list, labels, active):
    rows = []
    for f, lab in zip(feats_list, labels):
        cov = coverage_report(f)
        rows.append({"video": lab, **{k.replace("_", " "): round(100 * cov[k]) for k in active}})
    return pd.DataFrame(rows)


def show_report(rep, sug):
    n, N = rep["joints_scored"], rep["joints_total"]
    c1, c2, c3 = st.columns(3)
    c1.metric("Overall score", f"{rep['overall_score']:.1f}" if rep["overall_score"] is not None else "Withheld")
    c2.metric("Joints scored", f"{n}/{N}")
    t = rep["timing"]
    c3.metric("Mode / tempo", "Static hold" if t.get("static") else f"x{t['tempo_ratio']:.2f}")
    if rep.get("n_pairs", 1) > 1:
        st.caption(f"Combined from {rep['n_pairs']} video comparison(s).")

    if rep["overall_score"] is None:
        ps = rep.get("partial_score")
        st.error(f"Only {n}/{N} joints were visible enough to score, so no overall score is shown"
                 + (f" (partial score from those joints: {ps:.1f})." if ps is not None else ".")
                 + " Add another camera angle, or use a front/45-degree view with the whole body in frame and good lighting.")

    rows = []
    for name, j in rep["joints"].items():
        if "score" in j:
            rows.append({"joint": name, "score": round(j["score"], 1), "deviation (deg)": round(j["mean_abs_dev"], 1),
                         "severity": j["severity"], "best view": j.get("best_view", "-"),
                         "views agree": "no" if j.get("view_disagreement") else ("yes" if len(j.get("views", [])) > 1 else "-"),
                         "usable data %": round(100 * j["coverage"]), "low-confidence %": round(100 * j["frac_predicted"])})
        else:
            rows.append({"joint": name, "score": None, "deviation (deg)": None, "severity": "withheld",
                         "best view": "-", "views agree": "-", "usable data %": round(100 * j["coverage"]),
                         "low-confidence %": None})
    st.subheader("Per-joint results")
    st.dataframe(pd.DataFrame(rows), hide_index=True)

    st.subheader("What went wrong and how to improve")
    if sug["focus_first"]:
        st.markdown("**Focus on these first**")
        for i, w in enumerate(sug["focus_first"], 1):
            st.markdown(f"{i}. {w['finding']}")
            st.info(w["how_to_improve"])
        rest = sug["went_wrong"][len(sug["focus_first"]):]
        if rest:
            with st.expander(f"Other differences ({len(rest)})"):
                for w in rest:
                    st.markdown(f"- {w['finding']}  \n  *{w['how_to_improve']}*")
    else:
        st.success("No firm corrections for the joints that could be assessed.")
    if sug["uncertain"]:
        with st.expander(f"Possible issues - low confidence ({len(sug['uncertain'])})"):
            for w in sug["uncertain"]:
                st.markdown(f"- {w['finding']}  \n  *{w['note']}*")
    if sug["good"]:
        st.success("Looking good: " + ", ".join(sug["good"]))
    if sug["could_not_assess"]:
        st.warning("Could not assess: " + ", ".join(c["joint"] for c in sug["could_not_assess"])
                   + ". " + sug["could_not_assess"][0]["reason"])
    if sug["key_points"]:
        st.caption("Key points for this pose: " + " ".join(sug["key_points"]))
    st.caption(sug["disclaimer"])

    if not t.get("static"):
        with st.expander("Timing details"):
            st.write(f"Tempo ratio: {t['tempo_ratio']:.2f} (above 1 = slower than the reference)")
            st.write(f"Off-diagonal DTW steps: {100 * t['off_diagonal']:.0f}%  |  mean offset: {t['mean_offset']:.2f}")

    detail = [dict(joint=n, **v) for n, j in rep["joints"].items() for v in j.get("views", [])]
    if detail:
        with st.expander("How each camera view contributed"):
            st.caption("Weight = how much that view influenced the joint's result (well-seen views count more).")
            st.dataframe(pd.DataFrame(detail), hide_index=True)


# ------------------------------------------------------------------ sidebar
st.sidebar.header("Settings")
stride = st.sidebar.slider("Frame stride (higher = faster, less detail)", 1, 6, 3)
ASANAS = ["Anantasana", "Ardhakati Chakrasana", "Bhujangasana", "Kati Chakrasana", "Marjariasana", "Parvatasana",
          "Sarvangasana", "Tadasana", "Vajrasana", "Viparita Karani", "Other"]
exercise = st.sidebar.selectbox("Asana", ASANAS, index=2)
user = st.sidebar.text_input("User", "demo")
with st.sidebar.expander("Advanced"):
    cfg.tau = st.slider("Confidence threshold (tau)", 0.2, 0.9, cfg.tau, 0.05)
    cfg.soft_tau = st.slider("Soft threshold (soft_tau)", 0.0, cfg.tau, min(cfg.soft_tau, cfg.tau), 0.05,
                             help="Set equal to tau to turn soft gating off.")
    cfg.tol_deg = st.slider("Tolerance (deg)", 3.0, 20.0, cfg.tol_deg, 1.0)
    cfg.view_disagree_deg = st.slider("Flag views that differ by more than (deg)", 5.0, 40.0, cfg.view_disagree_deg, 1.0)
    if st.button("Clear landmark cache"):
        st.session_state.cache.clear()
        st.rerun()

cfg = config_for_exercise(exercise, cfg)          # asana-specific joint set (aeropose/config.py ASANA_PROFILES)
st.sidebar.caption("Joints scored for this exercise: " + ", ".join(cfg.active_names()))

tab_assess, tab_hist = st.tabs(["Assess", "History"])

# ------------------------------------------------------------------ assess tab
with tab_assess:
    ref_srcs = pick_videos("Reference video(s) - correct pose", "ref", allow_saved_ref=True,
                           tip="One is enough. Several correct references (different people or angles) reduce reliance on a single example.")
    st.divider()
    usr_srcs = pick_videos("Learner video(s)", "usr",
                           tip="Add the same pose recorded from different angles (front, side, 45 degrees). "
                               "Best: record all angles in one session. Separate attempts also work, but natural "
                               "differences between attempts may show up as 'views disagree'.")
    save_ref = st.checkbox("Save reference video(s) to refs/ after building", value=False,
                           disabled=all(s["kind"] == "saved" for s in ref_srcs) if ref_srcs else False)

    if st.button("Run Assessment", type="primary"):
        if not ref_srcs or not usr_srcs:
            st.warning("Choose at least one reference and one learner video.")
        else:
            try:
                refs = [features_for(s, f"reference: {s['name']}", stride) for s in ref_srcs]
                users = [features_for(s, f"learner: {s['name']}", stride) for s in usr_srcs]
            except Exception as e:                       # show the real error instead of a silent failure
                st.error(f"Pose extraction failed: {e}")
                st.stop()

            if save_ref:
                for s, f in zip(ref_srcs, refs):
                    if s["kind"] != "saved":
                        stem = f"{exercise.lower().replace(' ', '_')}_{s['label'].split(' ')[0].lower()}"
                        out = REFS_DIR / f"{stem}.npz"
                        save_features(out, f)
                        st.success(f"Saved reference to {rel(out)}")

            act = cfg.active_names()
            ref_labels = [f"{s['label']} ({s['name']})" for s in ref_srcs]
            usr_labels = [s["label"] if len({x['label'] for x in usr_srcs}) == len(usr_srcs) else f"{s['label']} ({s['name']})"
                          for s in usr_srcs]

            with st.expander("Joint visibility per video (% of frames usable)", expanded=len(usr_srcs) > 1):
                st.caption("Joints with low numbers in every learner video cannot be scored. Another camera angle may help.")
                st.write("Reference")
                st.dataframe(coverage_table(refs, ref_labels, act), hide_index=True)
                st.write("Learner")
                st.dataframe(coverage_table(users, usr_labels, act), hide_index=True)

            with st.spinner("Comparing and combining views..."):
                rep = assess_multi(users, refs, cfg, user_labels=usr_labels, ref_labels=ref_labels)
            sug = build_suggestions(rep, exercise)
            show_report(rep, sug)
            db.save_session(str(DB_PATH), user, exercise, rep)

# ------------------------------------------------------------------ history tab
with tab_hist:
    rows = db.history(str(DB_PATH), user)
    if not rows:
        st.info(f"No saved sessions for user '{user}' yet.")
    else:
        df = pd.DataFrame(rows, columns=["ts", "exercise", "overall", "tempo_ratio"])
        df["time"] = df["ts"].apply(lambda t: datetime.fromtimestamp(t).strftime("%Y-%m-%d %H:%M"))
        st.dataframe(df[["time", "exercise", "overall", "tempo_ratio"]], hide_index=True)
        scored = df.dropna(subset=["overall"])
        if len(scored) > 1:
            st.line_chart(scored.set_index("time")["overall"])
