"""Step 3b: train the asana recognizer and evaluate it on UNSEEN participants.

  python tools/train_asana_classifier.py --features features --manifest audit/manifest.csv --out models/asana_clf.joblib

--manifest is the CSV from tools/audit_dataset.py. Fill its 'participant' column (use the contact sheets); if it is empty
the 'group_guess_by4' column is used as a stand-in and the report is marked as based on a GUESS.
"""
import argparse, csv, json, sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from aeropose.asana_clf import train_classifier   # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", default="features"); ap.add_argument("--manifest")
    ap.add_argument("--out", default="models/asana_clf.joblib"); ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--max-iter", type=int, default=150); ap.add_argument("--max-frames-per-video", type=int, default=150)
    ap.add_argument("--min-videos", type=int, default=5)
    a = ap.parse_args()
    fd = Path(a.features)
    d = np.load(fd / "features_all.npz", allow_pickle=False)
    X, y, vid = d["X"], d["y"], d["video_id"]
    index = {int(r["video_id"]): r for r in csv.DictReader(open(fd / "features_index.csv"))}

    # drop asanas with too few videos, subsample frames per video to keep training fast
    rng = np.random.default_rng(0)
    counts = {c: len({v for v, yy in zip(vid, y) if yy == c}) for c in set(y.tolist())}
    keep_cls = {c for c, n in counts.items() if n >= a.min_videos}
    for c in sorted(set(counts) - keep_cls):
        print(f"skipping {c}: only {counts[c]} videos")
    sel = []
    for v in np.unique(vid):
        ii = np.where(vid == v)[0]
        if y[ii[0]] in keep_cls:
            sel += list(rng.choice(ii, min(len(ii), a.max_frames_per_video), replace=False))
    sel = np.array(sorted(sel)); X, y, vid = X[sel], y[sel], vid[sel]

    groups, how = None, "none (random split)"
    if a.manifest:
        man = {r["file"].replace("\\", "/").rsplit(".", 1)[0]: r for r in csv.DictReader(open(a.manifest))}
        g, used_guess = [], False
        for v in vid:
            r = man.get(index[int(v)]["file"])
            p = (r or {}).get("participant", "").strip()
            if not p and r:
                p, used_guess = "guess" + str(r.get("group_guess_by4", "")), True
            g.append(p or f"video{v}")
        groups = np.array(g)
        how = "participant column" if not used_guess else "GUESSED participants (consecutive groups of 4) - verify!"
    print(f"{len(y)} frames, {len(set(y))} asanas, {len(np.unique(vid))} videos. Cross-validation groups: {how}")

    bundle, report = train_classifier(X, y, groups, vid, n_splits=a.folds, max_iter=a.max_iter)
    cv = report["cv"]
    print(f"\nCV ({cv['kind']}): frame accuracy {cv['frame_acc_mean']:.3f} +/- {cv['frame_acc_std']:.3f}"
          + (f", video-level {cv['video_acc_mean']:.3f}" if cv["video_acc_mean"] is not None else ""))
    print("Per-asana recall:")
    for c, r in sorted(cv["per_class_recall"].items(), key=lambda kv: kv[1]):
        print(f"  {c:<22}{r:.2f}")
    import joblib
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, a.out)
    json.dump({**report, "groups": how}, open(str(Path(a.out).with_suffix(".report.json")), "w"), indent=2)
    print(f"\nSaved {a.out} and the evaluation report next to it.")


if __name__ == "__main__":
    main()
