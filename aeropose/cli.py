import argparse, json, os
import numpy as np
from .config import Config, config_for_exercise
from .suggestions import build_suggestions, format_suggestions
from .pipeline import landmarks_to_features, save_features, load_features, coverage_report
from .scoring import assess, assess_multi, format_report
from . import db


def main():
    ap = argparse.ArgumentParser(prog="aeropose")
    sp = ap.add_subparsers(dest="cmd", required=True)

    p = sp.add_parser("extract", help="video -> raw landmarks (.npz)")
    p.add_argument("--video", required=True); p.add_argument("--out", required=True)
    p.add_argument("--stride", type=int, default=2)

    p = sp.add_parser("reference", help="instructor video -> reference angle sequence (.npz)")
    p.add_argument("--video", required=True); p.add_argument("--out", required=True)
    p.add_argument("--stride", type=int, default=2)

    p = sp.add_parser("assess", help="learner video vs reference")
    p.add_argument("--ref", required=True, nargs="+", help="one or more reference .npz files")
    p.add_argument("--video", required=True, nargs="+", help="one or more learner videos (different camera views)")
    p.add_argument("--views", nargs="*", help="optional labels for the learner videos, e.g. front side")
    p.add_argument("--stride", type=int, default=2); p.add_argument("--json")
    p.add_argument("--db"); p.add_argument("--user", default="default"); p.add_argument("--exercise", default="exercise")

    p = sp.add_parser("live", help="webcam assessment against a reference")
    p.add_argument("--ref", required=True); p.add_argument("--cam", type=int, default=0)
    p.add_argument("--db"); p.add_argument("--user", default="default"); p.add_argument("--exercise", default="exercise")

    p = sp.add_parser("evaluate", help="occlusion-suppression and speed experiments")
    p.add_argument("--landmarks", help="npz from `extract` of a clip with confidently detected joints")
    p.add_argument("--ref", help="reference npz for the speed experiment")

    p = sp.add_parser("history", help="show saved session scores")
    p.add_argument("--db", required=True); p.add_argument("--user", default="default")

    p = sp.add_parser("multi", help="multi-person demo on a video: boxes, asana label, corrections")
    p.add_argument("--video", required=True); p.add_argument("--out", required=True)
    p.add_argument("--asana", help="force this asana for everyone (skips the classifier)")
    p.add_argument("--model", default="models/asana_clf.joblib"); p.add_argument("--stride", type=int, default=2)
    p.add_argument("--max-people", type=int, default=4); p.add_argument("--max-frames", type=int)
    p.add_argument("--show", action="store_true")

    p = sp.add_parser("multi-live", help="multi-person demo from a webcam")
    p.add_argument("--cam", type=int, default=0); p.add_argument("--asana")
    p.add_argument("--model", default="models/asana_clf.joblib"); p.add_argument("--max-people", type=int, default=4)

    a = ap.parse_args()
    cfg = Config()

    if a.cmd == "extract":
        from .pose_extractor import extract_video
        d = extract_video(a.video, a.stride, cfg)
        np.savez_compressed(a.out, **d)
    elif a.cmd == "reference":
        from .pose_extractor import extract_video
        d = extract_video(a.video, a.stride, cfg)
        feats = landmarks_to_features(d["world"], d["conf"], d["fps"], cfg)
        save_features(a.out, feats)
        cov = coverage_report(feats)
        print("Saved reference to", a.out)
        print("Reference joint coverage:", {k: f"{100 * v:.0f}%" for k, v in cov.items()})
        bad = [k for k, v in cov.items() if v < 0.8]
        if bad:
            print("WARNING: poorly visible in this reference:", bad, "- re-record from a view where these joints are visible.")
    elif a.cmd == "assess":
        from .pose_extractor import extract_video
        refs = [load_features(r) for r in a.ref]
        users = []
        for v in a.video:
            d = extract_video(v, a.stride, cfg)
            users.append(landmarks_to_features(d["world"], d["conf"], d["fps"], cfg))
        cfg = config_for_exercise(a.exercise, cfg)
        labels = a.views if a.views and len(a.views) == len(a.video) else [os.path.basename(v) for v in a.video]
        rep = assess_multi(users, refs, cfg, user_labels=labels, ref_labels=[os.path.basename(r) for r in a.ref])
        print(format_report(rep))
        sug = build_suggestions(rep, a.exercise)
        print("\n" + format_suggestions(sug))
        rep["suggestions"] = sug
        if a.json:
            json.dump(rep, open(a.json, "w"), indent=2)
        if a.db:
            db.save_session(a.db, a.user, a.exercise, rep)
    elif a.cmd == "live":
        from .live import run_live
        run_live(a.ref, a.cam, cfg, a.user, a.exercise, a.db)
    elif a.cmd == "evaluate":
        from .evaluate import occlusion_experiment, print_occlusion, speed_experiment, print_speed
        if a.landmarks:
            d = np.load(a.landmarks)
            print_occlusion(occlusion_experiment(d["world"], d["conf"], float(d["fps"]), cfg), float(d["fps"]))
        if a.ref:
            r = load_features(a.ref)
            print_speed(speed_experiment(r["theta"], r["status"], cfg))
    elif a.cmd in ("multi", "multi-live"):
        from .multi_pose import MultiPoseExtractor
        from .multi import MultiPersonAssessor, process_video, run_live
        ext = MultiPoseExtractor(None, cfg, max_people=a.max_people)
        factory = lambda fps: MultiPersonAssessor(ext, cfg, asana=a.asana, clf_path=a.model, fps=fps)
        if a.cmd == "multi":
            import cv2
            cap = cv2.VideoCapture(a.video)
            if not cap.isOpened():
                raise IOError(f"Cannot open input video: {a.video}")
            total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0
            fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
            cap.release()
            limit = min(total, a.max_frames) if a.max_frames and total else (a.max_frames or total)
            model_state = "fixed asana" if a.asana else (
                f"classifier {a.model}" if os.path.exists(a.model) else "no classifier (asana labels disabled)"
            )
            print(f"[1/4] Input opened: {a.video}")
            print(f"      {total or 'unknown'} frames at {fps:.1f} FPS; analyzing every {a.stride} frame(s)")
            if a.max_frames:
                print(f"      frame limit: {a.max_frames}")
            print(f"[2/4] Pose detector ready; using {model_state}")
            last_report = [-1]

            def report(progress):
                pct = min(100, int(progress * 100))
                step = pct // 5
                if step != last_report[0]:
                    last_report[0] = step
                    done = int(progress * limit) if limit else 0
                    print(f"[3/4] Processing: {pct:3d}% ({done}/{limit or '?'} frames)", flush=True)

            info = process_video(a.video, a.out, factory, a.stride, a.max_frames,
                                 progress_cb=report, show=a.show)
            print(f"[4/4] Finished. Annotated video: {a.out}")
            if os.path.exists(a.out):
                print(f"      Output size: {os.path.getsize(a.out) / (1024 * 1024):.1f} MB")
        else:
            info = {"people": run_live(factory, a.cam)}
        print(json.dumps(info, indent=2))
    elif a.cmd == "history":
        for ts, ex, s, tr in db.history(a.db, a.user):
            print(f"{ts:.0f}  {ex:<15} score={s:.1f}  tempo={tr:.2f}")


if __name__ == "__main__":
    main()
