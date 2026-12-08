"""Tests for the multi-person demo pipeline (no MediaPipe / camera needed): uses synthetic skeletons."""
import os, tempfile
import numpy as np
import cv2
from aeropose.config import Config, ANGLE_NAMES
from aeropose.synthetic import make_person, FakeExtractor
from aeropose.features import compute_features, mirror_features, FEATURE_NAMES
from aeropose.angles import angle_sequence
from aeropose.tracker import PersonTracker
from aeropose.asana_clf import train_classifier, AsanaClassifier
from aeropose.rules import calibrate_rules, RuleEngine
from aeropose.multi import MultiPersonAssessor, process_video
from aeropose.overlay import draw_people

cfg = Config()
rng = np.random.default_rng(0)
W, H = 640, 480

# 1. tracker keeps identities
tr = PersonTracker(cfg, 15.0)
ids = []
for f in range(30):
    dets = [make_person(180 + f, rng=rng), make_person(460 - f, rng=rng)]
    ids.append(sorted(t.id for t in tr.update(dets)))
assert ids[-1] == [1, 2] and tr.next_id == 3, (ids[-1], tr.next_id)
print("1. tracker keeps 2 stable IDs")

# 2. features + mirror
d = make_person(arms="up", elbow_bend=0.3)
th, ast = angle_sequence(d.world[None], np.zeros((1, 33), int))
f = compute_features(th[0], ast[0], d.img_px, d.conf)
assert np.isfinite(f).sum() >= 20 and np.allclose(mirror_features(mirror_features(f)), f, equal_nan=True)
print(f"2. features ok ({len(FEATURE_NAMES)} dims, mirror is an involution)")

# 3. rule corrections for a fixed asana (as in the demo: Tadasana, arms overhead)
def script(n):
    return [make_person(180, arms="up", elbow_bend=0.5, feet_half=0.25, rng=rng),      # bent elbows + feet apart
            make_person(460, arms="up", elbow_bend=0.0, feet_half=0.05, rng=rng)]      # correct
asr = MultiPersonAssessor(FakeExtractor(script), cfg, asana="Tadasana", fps=15.0)
for n in range(30):
    people = asr.step(np.zeros((H, W, 3), np.uint8), n * 66.0, dt=1 / 15)
a_, b_ = sorted(people, key=lambda p: p.bbox[0])
assert {"Straighten your left elbow", "Straighten your right elbow", "Put your feet together"} <= set(a_.issues), a_.issues
assert b_.issues == [] and b_.checked, b_.issues
print("3. demo-style corrections ok:", a_.issues)

# 4. overlay draws
frame = np.zeros((H, W, 3), np.uint8)
draw_people(frame, people)
assert frame.sum() > 0
print("4. overlay ok")

# 5. asana classifier on unseen 'participants' (synthetic) + live labelling without a fixed asana
def sample(kind, pid):
    r = np.random.default_rng(pid * 7 + hash(kind) % 100)
    kw = {"Tadasana": dict(arms="down"), "Urdhva": dict(arms="up"), "Fold": dict(arms="down", fold=1.1)}[kind]
    det = make_person(cx=r.uniform(150, 450), height_px=r.uniform(220, 330), rng=r, feet_half=r.uniform(0.05, 0.15), **kw)
    th, ast = angle_sequence(det.world[None], np.zeros((1, 33), int))
    return compute_features(th[0], ast[0], det.img_px, det.conf)
X, y, g = [], [], []
for pid in range(12):
    for kind in ("Tadasana", "Urdhva", "Fold"):
        for _ in range(25):
            X.append(sample(kind, pid)); y.append(kind); g.append(f"p{pid}")
bundle, rep = train_classifier(np.array(X), np.array(y), np.array(g), n_splits=4, max_iter=40, verbose=False)
assert rep["cv"]["frame_acc_mean"] > 0.95, rep["cv"]
import joblib
mp = os.path.join(tempfile.mkdtemp(), "clf.joblib"); joblib.dump(bundle, mp)
def script2(n):
    return [make_person(180, arms="up", rng=rng), make_person(460, arms="down", fold=1.1, rng=rng)]
asr = MultiPersonAssessor(FakeExtractor(script2), cfg, clf_path=mp, fps=15.0)
for n in range(40):
    people = asr.step(np.zeros((H, W, 3), np.uint8), n * 66.0, dt=1 / 15)
labels = {p.id: p.asana for p in people}
assert sorted(labels.values()) == ["Fold", "Urdhva"], labels
print(f"5. classifier ok (group-CV frame acc {rep['cv']['frame_acc_mean']:.3f}); live labels {labels}")

# 6. calibration -> rules
meds = np.full((20, len(FEATURE_NAMES)), np.nan)
for n in ("left_elbow", "right_elbow", "left_knee", "right_knee", "left_hip", "right_hip", "left_shoulder", "right_shoulder"):
    meds[:, FEATURE_NAMES.index(n)] = rng.normal(150, 4, 20)
rules = calibrate_rules({"Bhujangasana": meds}, margin=8.0, min_videos=8)
chk = {c["feature"]: c for c in rules["asanas"]["bhujangasana"]["checks"]}
assert chk["left_elbow"]["lo"] < 150 < chk["left_elbow"]["hi"] and chk["left_hip"]["msg_high"] == "Bend your waist more"
rp = os.path.join(tempfile.mkdtemp(), "cal.json")
import json; json.dump(rules, open(rp, "w"))
eng = RuleEngine(calibrated_path=rp)
m = {n: 150.0 for n in ANGLE_NAMES}; m["left_elbow"] = 175.0
assert [i.msg for i in eng.check("Bhujangasana", m)] == ["Bend your left elbow slightly"]
print("6. calibration + rule engine ok")

# 7. end-to-end video processing with stride and H.264 re-encode
tmp = tempfile.mkdtemp(); src, out = os.path.join(tmp, "in.mp4"), os.path.join(tmp, "out.mp4")
w = cv2.VideoWriter(src, cv2.VideoWriter_fourcc(*"mp4v"), 15, (W, H))
for _ in range(60):
    w.write(np.full((H, W, 3), 60, np.uint8))
w.release()
info = process_video(src, out, lambda fps: MultiPersonAssessor(FakeExtractor(script), cfg, asana="tadasana", fps=fps), stride=2)
cap = cv2.VideoCapture(out); n_out = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)); cap.release()
assert info["frames"] == 60 and abs(n_out - 60) <= 1 and len(info["people"]) == 2
iss = {m_["message"] for p in info["people"] for m_ in p["issues"]}
assert "Put your feet together" in iss
print(f"7. process_video ok: {info['frames']} frames in -> {n_out} out, summary: {info['people'][0]}")
print("\nMULTI-PERSON TESTS PASSED")
