"""Turn an assessment report into: what went wrong, how to improve, what could not be assessed."""
from .config import config_for_exercise, ANGLE_NAMES
from . import cues

SEV_WORD = {"minor": "small", "moderate": "noticeable", "major": "large"}
SEV_RANK = {"major": 0, "moderate": 1, "minor": 2}


def _asana_key(exercise):
    key = exercise.lower().replace(" ", "").replace("_", "").replace("-", "")
    return next((k for k in cues.ASANA if k in key), None)


def _kind(joint):
    return joint.split("_", 1)[1]                      # left_elbow -> elbow


def _nice(joint):
    return joint.replace("_", " ")


def _lookup(asana, joint, direction):
    kind = _kind(joint)
    for table in ((cues.ASANA.get(asana, {}) if asana else {}), cues.GENERIC):
        if kind in table and direction in table[kind]:
            return table[kind][direction]
    return ("Your {j} differs from the reference.", "Compare your position with the reference video and adjust gently.")


def _phase_text(worst_phase, n_phases):
    if not worst_phase:
        return ""
    if n_phases == 4:
        return ["at the beginning of the movement", "in the first half", "in the second half", "toward the end"][worst_phase - 1]
    return f"in phase {worst_phase} of {n_phases}"


def build_suggestions(rep, exercise="", top_n=3):
    asana = _asana_key(exercise)
    static = rep["timing"].get("static", False)
    out = {"asana": asana, "focus_first": [], "went_wrong": [], "uncertain": [], "good": [],
           "could_not_assess": [], "key_points": cues.ASANA.get(asana, {}).get("key_points", []),
           "disclaimer": cues.DISCLAIMER}

    def make(f):
        js = rep["joints"][f["joint"]]
        if f.get("view_disagreement"):
            return {"joint": f["joint"], "severity": f["severity"], "deviation_deg": round(js["mean_abs_dev"], 1),
                    "finding": f"Your {_nice(f['joint'])} gave different results in different camera views "
                               f"(they differ by about {js['view_spread']:.0f} degrees), so we cannot tell which way to adjust it.",
                    "how_to_improve": "Record this pose again with the whole body in frame from the front and from the side, then compare."}
        direction = "more" if js["mean_signed_dev"] > 0 else "less"
        finding, fix = _lookup(asana, f["joint"], direction)
        phase = "" if static else _phase_text(f.get("worst_phase"), rep["n_phases"])
        return {"joint": f["joint"], "severity": f["severity"],
                "deviation_deg": round(js["mean_abs_dev"], 1),
                "finding": finding.format(j=_nice(f["joint"])).rstrip(".") + f" (about {js['mean_abs_dev']:.0f} degrees difference, {SEV_WORD[f['severity']]})"
                           + (f", mostly {phase}" if phase else "") + ".",
                "how_to_improve": fix}

    firm = sorted(rep["feedback"], key=lambda f: (SEV_RANK[f["severity"]], -rep["joints"][f["joint"]]["mean_abs_dev"]))
    out["went_wrong"] = [make(f) for f in firm]
    out["focus_first"] = out["went_wrong"][:top_n]
    out["uncertain"] = [dict(make(f), note=("The camera views disagree about this joint, so please check it yourself."
                                            if f.get("view_disagreement") else
                                            "This joint was partly hidden from the camera, so please check it yourself or re-record."))
                        for f in rep.get("uncertain_feedback", [])]
    flagged = {f["joint"] for f in firm} | {f["joint"] for f in rep.get("uncertain_feedback", [])}
    out["good"] = [_nice(n) for n, j in rep["joints"].items()
                   if "score" in j and n not in flagged and j["severity"] == "ok" and not j["low_confidence"]]
    out["could_not_assess"] = [{"joint": _nice(n),
                                "reason": "This joint was hidden from the camera for most of the video. "
                                          "Record from the front or at a 45-degree angle with your whole body in frame."}
                               for n, j in rep["joints"].items() if "score" not in j]
    return out


def format_suggestions(s):
    L = []
    if s["focus_first"]:
        L.append("Focus on these first:")
        L += [f"  {i + 1}. {w['finding']}\n     -> {w['how_to_improve']}" for i, w in enumerate(s["focus_first"])]
        rest = s["went_wrong"][len(s["focus_first"]):]
        if rest:
            L.append("Also:")
            L += [f"  - {w['finding']}\n     -> {w['how_to_improve']}" for w in rest]
    else:
        L.append("No firm corrections for the joints we could assess.")
    if s["uncertain"]:
        L.append("Possible issues (low confidence):")
        L += [f"  - {w['finding']} {w['note']}" for w in s["uncertain"]]
    if s["good"]:
        L.append("Looking good: " + ", ".join(s["good"]) + ".")
    if s["could_not_assess"]:
        L.append("Could not assess: " + ", ".join(c["joint"] for c in s["could_not_assess"]) + ". " + s["could_not_assess"][0]["reason"])
    if s["key_points"]:
        L.append("Key points for this pose: " + " ".join(s["key_points"]))
    L.append(s["disclaimer"])
    return "\n".join(L)
