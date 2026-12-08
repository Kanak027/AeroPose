"""Aligned deviation scoring + uncertainty-aware corrective feedback."""
import numpy as np
from .config import Config, ANGLE_NAMES
from .dtw_align import reliability, cost_matrix, dtw, warping_measure


def joint_score(dev, cfg):
    """100 at/below tolerance, linearly down to 0 at cfg.max_dev_deg."""
    return float(100 * np.clip(1 - max(0.0, dev - cfg.tol_deg) / (cfg.max_dev_deg - cfg.tol_deg), 0, 1))


def severity(dev, cfg):
    if dev < cfg.tol_deg: return "ok"
    if dev < cfg.minor_deg: return "minor"
    if dev < cfg.moderate_deg: return "moderate"
    return "major"


def advice(joint, signed, mag):
    name = joint.replace("_", " ")
    hinge = joint.endswith(("elbow", "knee"))
    if signed > 0:   # learner angle larger than reference
        return f"{name}: bend more (~{mag:.0f} deg)" if hinge else f"{name}: close the angle by ~{mag:.0f} deg"
    return f"{name}: straighten more (~{mag:.0f} deg)" if hinge else f"{name}: open the angle by ~{mag:.0f} deg"


def assess(u_theta, u_status, r_theta, r_status, cfg=None):
    """Align learner to reference with DTW and score. Returns a JSON-friendly dict."""
    cfg = cfg or Config()
    if is_static(r_theta, r_status, cfg):
        return assess_hold(u_theta, u_status, r_theta, r_status, cfg)
    w = cfg.weights_array()
    ur, rr = reliability(u_status, u_theta, cfg), reliability(r_status, r_theta, cfg)
    C = cost_matrix(u_theta, ur, r_theta, rr, w, cfg.missing_penalty)
    path, dtw_cost = dtw(C, cfg.dtw_band, cfg.step_penalty)
    i, j = path[:, 0], path[:, 1]
    signed = np.nan_to_num(u_theta[i]) - np.nan_to_num(r_theta[j])      # (P,K) learner - reference
    wt = ur[i] * rr[j]                                                  # (P,K) reliability weights
    M = len(r_theta)
    phase = np.minimum((j / M * cfg.n_phases).astype(int), cfg.n_phases - 1)

    joints, scores, used_w = {}, [], []
    active = set(cfg.active_names())
    for k, name in enumerate(ANGLE_NAMES):
        if name not in active:
            continue
        sw = wt[:, k].sum()
        coverage = float((wt[:, k] > 0).mean())
        if sw <= 1e-9 or coverage < cfg.min_coverage:
            joints[name] = {"status": "insufficient_data", "coverage": coverage}
            continue
        mean_abs = float((wt[:, k] * np.abs(signed[:, k])).sum() / sw)
        mean_signed = float((wt[:, k] * signed[:, k]).sum() / sw)
        frac_pred = float(((wt[:, k] > 0) & (wt[:, k] < 1)).mean())
        per_phase = []
        for p in range(cfg.n_phases):
            m = (phase == p) & (wt[:, k] > 0)
            per_phase.append(float(np.average(np.abs(signed[m, k]), weights=wt[m, k])) if m.any() else None)
        s = joint_score(mean_abs, cfg)
        joints[name] = {"mean_abs_dev": mean_abs, "mean_signed_dev": mean_signed, "score": s,
                        "severity": severity(mean_abs, cfg), "coverage": coverage,
                        "frac_predicted": frac_pred, "low_confidence": frac_pred > cfg.uncertain_frac,
                        "phase_dev": per_phase}
        scores.append(s); used_w.append(w[k])

    return _finish(joints, scores, used_w, cfg, timing=warping_measure(path, len(u_theta), M),
                   dtw_cost=float(dtw_cost), path_len=int(len(path)))


def _finish(joints, scores, used_w, cfg, timing, dtw_cost=None, path_len=None):
    n_total = len(cfg.active_names())
    partial = float(np.average(scores, weights=used_w)) if scores else None
    enough = len(scores) >= cfg.min_joints_frac * n_total
    overall = partial if enough else None          # never headline a score built from a few joints
    feedback, uncertain = [], []
    for name, js in joints.items():
        if js.get("severity") in (None, "ok", ) or "score" not in js:
            continue
        valid_ph = [(d, p) for p, d in enumerate(js["phase_dev"]) if d is not None]
        worst = max(valid_ph)[1] + 1 if valid_ph else None
        text = advice(name, js["mean_signed_dev"], js["mean_abs_dev"])
        if js.get("view_disagreement"):
            text += "  [camera views disagree]"
        item = {"joint": name, "severity": js["severity"], "worst_phase": worst,
                "text": text, "low_confidence": js["low_confidence"],
                "view_disagreement": bool(js.get("view_disagreement"))}
        # corrections built mostly from occluded/guessed joints are not issued as instructions
        (uncertain if js["low_confidence"] else feedback).append(item)
    order = {"major": 0, "moderate": 1, "minor": 2}
    feedback.sort(key=lambda f: order[f["severity"]]); uncertain.sort(key=lambda f: order[f["severity"]])
    return {"overall_score": overall, "partial_score": partial, "joints_scored": len(scores),
            "joints_total": n_total, "dtw_cost": dtw_cost, "timing": timing,
            "joints": joints, "feedback": feedback, "uncertain_feedback": uncertain, "n_phases": cfg.n_phases, "path_length": path_len}


def is_static(r_theta, r_status, cfg):
    """A reference whose reliable joint angles barely change is a hold (e.g. Tadasana): DTW timing is meaningless."""
    th = np.where(r_status < 2, r_theta, np.nan)
    keep = np.array([n in set(cfg.active_names()) for n in ANGLE_NAMES])
    with np.errstate(all="ignore"):
        sd = np.nanstd(th[:, keep], axis=0)
    return bool(np.isfinite(sd).any() and np.nanmean(sd) < cfg.static_std_deg)


def assess_hold(u_theta, u_status, r_theta, r_status, cfg):
    """Static-pose mode: compare robust (median) angles of the reliable frames, and report stability."""
    ur, rr = reliability(u_status, u_theta, cfg), reliability(r_status, r_theta, cfg)
    w = cfg.weights_array()
    joints, scores, used_w = {}, [], []
    active = set(cfg.active_names())
    for k, name in enumerate(ANGLE_NAMES):
        if name not in active:
            continue
        um, rm = ur[:, k] > 0, rr[:, k] > 0
        cov = float(min(um.mean(), rm.mean()))
        if um.sum() < 10 or rm.sum() < 10 or cov < cfg.min_coverage:
            joints[name] = {"status": "insufficient_data", "coverage": cov}
            continue
        u_med, r_med = np.median(u_theta[um, k]), np.median(r_theta[rm, k])
        signed = float(u_med - r_med)
        frac_low = float(((ur[:, k] > 0) & (ur[:, k] < 1)).mean())
        s = joint_score(abs(signed), cfg)
        joints[name] = {"mean_abs_dev": abs(signed), "mean_signed_dev": signed, "score": s,
                        "severity": severity(abs(signed), cfg), "coverage": cov, "frac_predicted": frac_low,
                        "low_confidence": frac_low > cfg.uncertain_frac, "phase_dev": [None] * cfg.n_phases,
                        "stability_deg": float(np.median(np.abs(u_theta[um, k] - u_med)))}
        scores.append(s); used_w.append(w[k])
    return _finish(joints, scores, used_w, cfg, timing={"static": True})


def format_report(rep):
    L = []
    s, n, N = rep["overall_score"], rep["joints_scored"], rep["joints_total"]
    if s is not None:
        L.append(f"Overall movement-quality score: {s:.1f}/100  (based on {n}/{N} joints)")
    else:
        ps = rep.get("partial_score")
        L.append(f"Overall movement-quality score: withheld - only {n}/{N} joints had enough reliable data"
                 + (f" (partial score from those joints: {ps:.1f})" if ps is not None else ""))
    t = rep["timing"]
    if t.get("static"):
        L.append("Mode: static hold (median-angle comparison); timing metrics not applicable")
    else:
        L.append(f"Timing: tempo ratio {t['tempo_ratio']:.2f} (>1 = slower than reference), "
                 f"off-diagonal steps {100 * t['off_diagonal']:.0f}%, mean offset {t['mean_offset']:.2f}")
    L.append("\nJoint            score  dev(deg)  severity   coverage  low-conf")
    for n, j in rep["joints"].items():
        if "score" in j:
            L.append(f"{n:<16} {j['score']:5.1f}  {j['mean_abs_dev']:7.1f}  {j['severity']:<9}  "
                     f"{100 * j['coverage']:6.0f}%  {100 * j['frac_predicted']:6.0f}%")
        else:
            L.append(f"{n:<16}  withheld (usable data only {100 * j['coverage']:.0f}%)")
    L.append("\nCorrections:")
    L += [f"  [{f['severity']}] {f['text']}" + (f"  (worst in phase {f['worst_phase']}/{rep['n_phases']})" if f['worst_phase'] else "")
          for f in rep["feedback"]] or ["  none - great form!"]
    if rep.get("uncertain_feedback"):
        L.append("\nPossible issues (low confidence - joint partly occluded, please verify):")
        L += [f"  [{f['severity']}] {f['text']}" for f in rep["uncertain_feedback"]]
    return "\n".join(L)


def assess_multi(users, refs, cfg=None, user_labels=None, ref_labels=None):
    """Late fusion over several learner videos (camera views) and several reference videos.

    Every (learner view, reference) pair is assessed on its own. Each joint is then combined across pairs with weights
    that favour pairs in which the joint was well seen (high coverage, few low-confidence samples). If reliable views
    disagree strongly for a joint, the joint is flagged instead of silently averaged."""
    cfg = cfg or Config()
    user_labels = user_labels or [f"view {i + 1}" for i in range(len(users))]
    ref_labels = ref_labels or [f"reference {i + 1}" for i in range(len(refs))]
    reps = [(ui, ri, assess(u["theta"], u["status"], r["theta"], r["status"], cfg))
            for ui, u in enumerate(users) for ri, r in enumerate(refs)]
    if len(reps) == 1:
        rep = reps[0][2]
        rep["n_pairs"] = 1
        return rep

    active = set(cfg.active_names())
    P = cfg.n_phases
    joints, scores, used_w = {}, [], []
    wvec = cfg.weights_array()
    for k, name in enumerate(ANGLE_NAMES):
        if name not in active:
            continue
        items, best_cov = [], 0.0
        for ui, ri, rep in reps:
            j = rep["joints"].get(name)
            if j is None:
                continue
            best_cov = max(best_cov, j.get("coverage", 0.0))
            if "score" in j:
                items.append((j["coverage"] * ((1 - j["frac_predicted"]) ** 2 + 0.05), ui, ri, j))
        if not items:
            joints[name] = {"status": "insufficient_data", "coverage": best_cov}
            continue
        W = sum(i[0] for i in items)
        avg = lambda f: sum(w * f(j) for w, _, _, j in items) / W
        mean_abs, signed, frac = avg(lambda j: j["mean_abs_dev"]), avg(lambda j: j["mean_signed_dev"]), avg(lambda j: j["frac_predicted"])
        wmax = max(i[0] for i in items)
        strong = [j["mean_signed_dev"] for w, _, _, j in items if w >= 0.25 * wmax]
        spread = (max(strong) - min(strong)) if len(strong) > 1 else 0.0
        disagree = spread > cfg.view_disagree_deg
        phase = []
        for p in range(P):
            pv = [(w, j["phase_dev"][p]) for w, _, _, j in items if j["phase_dev"][p] is not None]
            phase.append(sum(w * d for w, d in pv) / sum(w for w, _ in pv) if pv else None)
        best = max(items, key=lambda i: i[0])
        s = joint_score(mean_abs, cfg)
        joints[name] = {
            "mean_abs_dev": mean_abs, "mean_signed_dev": signed, "score": s,
            "severity": severity(mean_abs, cfg), "coverage": best_cov, "frac_predicted": frac,
            "low_confidence": frac > cfg.uncertain_frac or disagree, "view_disagreement": disagree,
            "view_spread": float(spread), "phase_dev": phase, "best_view": user_labels[best[1]],
            "views": [{"view": user_labels[ui], "reference": ref_labels[ri], "deviation": round(j["mean_abs_dev"], 1),
                       "signed": round(j["mean_signed_dev"], 1), "weight": round(w / W, 2)} for w, ui, ri, j in items]}
        scores.append(s); used_w.append(wvec[k])

    tims = [r["timing"] for _, _, r in reps]
    if sum(t.get("static", False) for t in tims) > len(tims) / 2:
        timing = {"static": True}
    else:
        dyn = [t for t in tims if not t.get("static")]
        timing = {k2: float(np.median([t[k2] for t in dyn])) for k2 in ("tempo_ratio", "off_diagonal", "mean_offset")}
    costs = [r["dtw_cost"] for _, _, r in reps if r.get("dtw_cost") is not None]
    rep = _finish(joints, scores, used_w, cfg, timing, float(np.mean(costs)) if costs else None,
                  int(np.mean([r["path_length"] or 0 for _, _, r in reps])))
    rep["n_pairs"] = len(reps)
    rep["view_labels"] = user_labels
    return rep
