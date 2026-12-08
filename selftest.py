"""Runs without a camera or MediaPipe: validates Kalman, angles, DTW, streaming DTW, scoring, experiments."""
import numpy as np
from aeropose.config import Config, MEASURED, PREDICTED, UNRELIABLE, ANGLE_NAMES
from aeropose.kalman_gate import GatedKalman
from aeropose.angles import angle_sequence
from aeropose.dtw_align import reliability, StreamingDTW
from aeropose.scoring import assess, format_report
from aeropose.evaluate import occlusion_experiment, print_occlusion, speed_experiment, print_speed, time_warp

cfg = Config()
rng = np.random.default_rng(1)

# 1. angle sanity: 90 deg at the vertex
P = np.zeros((1, 33, 3)); P[0, 13] = [0, 0, 0]; P[0, 11] = [1, 0, 0]; P[0, 15] = [0, 1, 0]
th, st = angle_sequence(P, np.zeros((1, 33), int))
assert abs(th[0, ANGLE_NAMES.index("left_elbow")] - 90) < 1e-6
print("1. angle ok")

# 2. Kalman: constant-velocity joint, 6-frame gap -> prediction close, status flagged
T, fps = 120, 30
t = np.arange(T) / fps
truth = np.stack([0.5 * t, 0.2 * np.sin(t), 0 * t], 1)
kf = GatedKalman(1, fps, tau=0.5, max_gap_s=0.5)
errs, sts = [], []
for k in range(T):
    c = 0.1 if 60 <= k < 66 else 0.9
    z = truth[k] + rng.normal(0, 0.01, 3) if c > .5 else truth[k] + 0.3
    p, s = kf.step(z[None], np.array([c]))
    errs.append(np.linalg.norm(p[0] - truth[k])); sts.append(s[0])
assert all(s == PREDICTED for s in sts[60:66]) and sts[70] == MEASURED
hold = max(np.linalg.norm(truth[k] - truth[59]) for k in range(60, 66))
assert max(errs[60:66]) < hold, (max(errs[60:66]), hold)
kf2 = GatedKalman(1, fps, max_gap_s=0.2)
for k in range(30):
    _, s = kf2.step(truth[k][None], np.array([0.9]))
for k in range(12):
    _, s = kf2.step(truth[0][None], np.array([0.0]))
assert s[0] == UNRELIABLE
print(f"2. kalman ok (gap error {max(errs[60:66]) * 100:.1f} cm vs hold-last {hold * 100:.1f} cm; long gap flagged UNRELIABLE)")

# 3. DTW + scoring: same movement at 1.4x slower should score high; a 35-deg left-knee error must be flagged
K = len(ANGLE_NAMES)
tt = np.linspace(0, 1, 150)[:, None]
ref = 120 + 35 * np.sin(2 * np.pi * (tt * (1 + 0.3 * np.arange(K)[None]) / 2 + 0.1 * np.arange(K)[None]))
ref_st = np.zeros_like(ref, int)
slow = time_warp(ref, 1.4, wobble=0.3, noise=1.5)
rep = assess(slow, np.zeros_like(slow, int), ref, ref_st, cfg)
assert rep["overall_score"] > 90, rep["overall_score"]
bad = slow.copy(); bad[:, ANGLE_NAMES.index("left_knee")] += 35
rep2 = assess(bad, np.zeros_like(bad, int), ref, ref_st, cfg)
assert rep2["feedback"][0]["joint"] == "left_knee" and rep2["feedback"][0]["severity"] == "major"
print(f"3. dtw/scoring ok (same movement slower: {rep['overall_score']:.1f}; with knee error: {rep2['overall_score']:.1f})")
print(format_report(rep2))

# 4. occluded joint is withheld / marked low-confidence instead of producing a false correction
st = np.zeros_like(bad, int); st[:, ANGLE_NAMES.index("right_hip")] = UNRELIABLE
rep3 = assess(bad, st, ref, ref_st, cfg)
assert rep3["joints"]["right_hip"]["status"] == "insufficient_data"
print("4. uncertainty-aware withholding ok")

# 5. streaming DTW tracks reference position on a 1.4x slower learner
ur = np.ones_like(slow); rr = reliability(ref_st, ref, cfg)
sd = StreamingDTW(ref, rr, cfg.weights_array(), cfg.missing_penalty)
est = [sd.push(slow[i], ur[i])[0] for i in range(len(slow))]
N, M = len(slow), len(ref)
u = np.linspace(0, 1, N); true_j = np.clip(u + 0.3 * np.sin(2 * np.pi * u) / (2 * np.pi), 0, 1) * (M - 1)
mae = np.mean(np.abs(np.array(est) - true_j))
assert mae < 0.12 * M, mae
print(f"5. streaming DTW ok (mean ref-index error {mae:.1f} of {M} frames)")

# 6. experiments on synthetic landmarks
T = 600; ph = rng.uniform(0, 6.28, (33, 3)); f = rng.uniform(0.2, 0.8, (33, 3)); base = rng.uniform(-.4, .4, (33, 3))
world = base + 0.15 * np.sin(2 * np.pi * f * (np.arange(T)[:, None, None] / 30) + ph)
print_occlusion(occlusion_experiment(world, np.ones((T, 33)), 30.0, cfg), 30.0)
print_speed(speed_experiment(ref, ref_st, cfg))
print("\nALL SELF-TESTS PASSED")

# ---- regression tests for issues found in the first real run ----
# 7. static pose: flat cost used to give ~95% off-diagonal steps; hold mode must not report timing
stat = 170 + rng.normal(0, 1.0, (400, K)); stat_ref = 170 + rng.normal(0, 1.0, (300, K))
r = assess(stat, np.zeros_like(stat, int), stat_ref, np.zeros_like(stat_ref, int), cfg)
assert r["timing"].get("static") and r["overall_score"] > 95
from aeropose.dtw_align import cost_matrix, dtw
Cf = cost_matrix(stat, np.ones_like(stat), stat_ref, np.ones_like(stat_ref), cfg.weights_array(), 15)
path, _ = dtw(Cf, cfg.dtw_band, cfg.step_penalty)
offd = np.mean(~((np.diff(path, axis=0) == 1).all(1)))
print(f"7. static hold ok (hold mode used; DTW off-diagonal on flat data {100 * offd:.0f}% vs 95% before)")
# 8. only 3/10 joints usable -> no headline score
st3 = np.full_like(slow, 2, dtype=int); st3[:, [6, 7, 8]] = 0
r = assess(slow, st3, ref, ref_st, cfg)
assert r["overall_score"] is None and r["joints_scored"] == 3 and r["partial_score"] is not None
print("8. overall score withheld when only 3/10 joints are usable")
# 9. soft gating: persistent low-confidence (0.3) joint stays usable as 'low confidence', not unreliable
kf = GatedKalman.from_config(cfg, 1, 15.0)
for k in range(60):
    p, s = kf.step(np.array([[0.1, 0.2, 0.3]]), np.array([0.3]))
assert s[0] == PREDICTED and np.allclose(p[0], [0.1, 0.2, 0.3], atol=1e-6)
print("9. soft gating ok")
# 10. asana profile: only profile joints count toward 'enough joints'
from aeropose.config import config_for_exercise
pc = config_for_exercise("Bhujangasana")
assert "left_ankle" not in pc.active_names() and "left_neck" in pc.active_names()
stp = np.full_like(slow, 2, dtype=int)
for nme in ["left_elbow", "left_shoulder", "left_hip", "right_elbow", "left_neck"]:
    stp[:, ANGLE_NAMES.index(nme)] = 0
r = assess(slow, stp, ref, ref_st, pc)
assert r["overall_score"] is not None and r["joints_total"] == len(pc.active_names())
assert "left_ankle" not in r["joints"]
print(f"10. asana profile ok ({r['joints_scored']}/{r['joints_total']} joints, ankles ignored for Bhujangasana)")
# 11. a correction resting on occluded (low-confidence) samples is NOT issued as an instruction
stl = np.zeros_like(bad, int); stl[:, ANGLE_NAMES.index("left_knee")] = PREDICTED
r = assess(bad, stl, ref, ref_st, cfg)
assert all(f["joint"] != "left_knee" for f in r["feedback"])
assert any(f["joint"] == "left_knee" for f in r["uncertain_feedback"])
print("11. low-confidence corrections separated from firm corrections")
# 12. suggestions: what went wrong + how to improve + could-not-assess
from aeropose.suggestions import build_suggestions, format_suggestions
stc = np.zeros_like(bad, int); stc[:, ANGLE_NAMES.index("right_hip")] = UNRELIABLE
rep_s = assess(bad, stc, ref, ref_st, cfg)
sg = build_suggestions(rep_s, "Bhujangasana")
assert sg["focus_first"][0]["joint"] == "left_knee" and sg["focus_first"][0]["how_to_improve"]
assert any(c["joint"] == "right hip" for c in sg["could_not_assess"])
print("12. suggestions ok\n" + format_suggestions(sg))
# 13. multi-view fusion: each view hides a different joint; fusion scores both
from aeropose.scoring import assess_multi
vA = bad.copy(); vB = bad.copy()
sA = np.zeros_like(bad, int); sB = np.zeros_like(bad, int)
sA[:, ANGLE_NAMES.index("right_hip")] = UNRELIABLE          # front view cannot see right hip
sB[:, ANGLE_NAMES.index("left_knee")] = UNRELIABLE          # side view cannot see left knee
single = assess(vB, sB, ref, ref_st, cfg)
assert single["joints"]["left_knee"].get("status") == "insufficient_data"
fused = assess_multi([dict(theta=vA, status=sA), dict(theta=vB, status=sB)], [dict(theta=ref, status=ref_st)], cfg, ["front", "side"])
assert "score" in fused["joints"]["left_knee"] and "score" in fused["joints"]["right_hip"]
assert fused["joints"]["left_knee"]["best_view"] == "front" and fused["feedback"][0]["joint"] == "left_knee"
print("13. multi-view fusion ok (single side view withheld left knee; fused result scored it from the front view)")
# 14. disagreeing views are flagged, not silently averaged
vC = slow.copy(); vC[:, ANGLE_NAMES.index("left_knee")] += 35
vD = slow.copy(); vD[:, ANGLE_NAMES.index("left_knee")] -= 35
z0 = np.zeros_like(slow, int)
fd = assess_multi([dict(theta=vC, status=z0), dict(theta=vD, status=z0)], [dict(theta=ref, status=ref_st)], cfg, ["front", "side"])
assert fd["joints"]["left_knee"]["view_disagreement"] and any(f["joint"] == "left_knee" for f in fd["uncertain_feedback"])
sgd = build_suggestions(fd, "tadasana")
assert "different camera views" in sgd["uncertain"][0]["finding"]
print("14. view disagreement flagged as low-confidence")
# 15. two references x two views
f4 = assess_multi([dict(theta=vA, status=sA), dict(theta=vB, status=sB)],
                  [dict(theta=ref, status=ref_st), dict(theta=ref + 1.0, status=ref_st)], cfg)
assert f4["n_pairs"] == 4
print("15. multi-reference fusion ok")
print("NEW TESTS PASSED")
