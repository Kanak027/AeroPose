"""Step 3a: turn a folder-per-asana video dataset (e.g. YAR 'Videos/<Asana>/<n>.mp4') into feature files.

  python tools/build_features.py --root "D:/yar/Videos" --out features --stride 5 --resume
  python tools/build_features.py --root "D:/yar/Videos" --out features --sample 6        # quick trial run

Writes features/<Asana>/<stem>.npz per video, then merges everything into features_all.npz + features_index.csv.
The first/last `--trim` fraction of every video is dropped (people walking into / out of position).
"""
import argparse, csv, re, sys, warnings
from pathlib import Path
import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from aeropose.config import Config                          # noqa: E402
from aeropose.multi_pose import MultiPoseExtractor          # noqa: E402
from aeropose.kalman_gate import GatedKalman                # noqa: E402
from aeropose.angles import angle_sequence                  # noqa: E402
from aeropose.features import compute_features, FEATURE_NAMES   # noqa: E402

VIDEO_EXT = {".mp4", ".mov", ".avi", ".mkv", ".m4v", ".wmv", ".flv", ".mpg", ".mpeg", ".3gp", ".webm"}
natural = lambda p: (int(re.match(r"\d+", p.stem).group()) if re.match(r"\d+", p.stem) else 10 ** 9, p.name.lower())


def process_video(path, stride, cfg):
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        return None
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    ext = MultiPoseExtractor(None, cfg, max_people=1)
    kf = GatedKalman.from_config(cfg, 33, fps / stride)
    feats, idxs, detected, i = [], [], 0, 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if i % stride == 0:
            dets = ext.process(frame, 1000.0 * i / fps)
            if dets:
                d = max(dets, key=lambda d: (d.bbox[2] - d.bbox[0]) * (d.bbox[3] - d.bbox[1]))
                pos, lst = kf.step(d.world, d.conf)
                th, ast = angle_sequence(pos[None], lst[None])
                feats.append(compute_features(th[0], ast[0], d.img_px, d.conf))
                idxs.append(i); detected += 1
            else:
                kf.step(np.full((33, 3), np.nan), np.zeros(33))
        i += 1
    cap.release()
    n_proc = max(1, (i + stride - 1) // stride)
    return {"feats": np.array(feats), "frame_idx": np.array(idxs), "fps": fps, "n_frames": i,
            "detected_frac": detected / n_proc}


def merge(out_dir, trim, min_frames):
    Xs, ys, vids, files, rows, meds = [], [], [], [], [], []
    for vid, f in enumerate(sorted(out_dir.rglob("*.npz"))):
        if f.name == "features_all.npz":
            continue
        d = np.load(f, allow_pickle=False)
        X, n = d["feats"], int(d["n_frames"])
        if len(X) == 0:
            continue
        keep = (d["frame_idx"] >= trim * n) & (d["frame_idx"] <= (1 - trim) * n)
        X = X[keep]
        if len(X) < min_frames:
            continue
        asana, rel = f.parent.name, f"{f.parent.name}/{f.stem}"
        Xs.append(X); ys += [asana] * len(X); vids += [len(rows)] * len(X)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            meds.append(np.nanmedian(X, axis=0))
        rows.append({"video_id": len(rows), "asana": asana, "file": rel, "n_frames_used": len(X),
                     "detected_frac": round(float(d["detected_frac"]), 3)})
        files.append(rel)
    if not rows:
        print("Nothing to merge."); return
    np.savez_compressed(out_dir / "features_all.npz", X=np.vstack(Xs), y=np.array(ys), video_id=np.array(vids),
                        video_median=np.vstack(meds), video_asana=np.array([r["asana"] for r in rows]),
                        feature_names=np.array(FEATURE_NAMES))
    with open(out_dir / "features_index.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    print(f"Merged {len(rows)} videos, {sum(len(x) for x in Xs)} frames -> {out_dir / 'features_all.npz'}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True); ap.add_argument("--out", default="features")
    ap.add_argument("--stride", type=int, default=5); ap.add_argument("--sample", type=int)
    ap.add_argument("--asana", nargs="*"); ap.add_argument("--resume", action="store_true")
    ap.add_argument("--trim", type=float, default=0.10); ap.add_argument("--min-frames", type=int, default=15)
    a = ap.parse_args()
    root, out, cfg = Path(a.root), Path(a.out), Config()
    for adir in sorted(d for d in root.iterdir() if d.is_dir()):
        if a.asana and adir.name not in a.asana:
            continue
        vids = sorted([p for p in adir.iterdir() if p.suffix.lower() in VIDEO_EXT], key=natural)
        if a.sample:
            vids = vids[:a.sample]
        (out / adir.name).mkdir(parents=True, exist_ok=True)
        print(f"{adir.name}: {len(vids)} videos")
        for p in vids:
            dst = out / adir.name / f"{p.stem}.npz"
            if a.resume and dst.exists():
                continue
            r = process_video(p, a.stride, cfg)
            if r is None:
                print(f"  cannot open {p.name} (re-encode with ffmpeg?)"); continue
            np.savez_compressed(dst, **r)
    merge(out, a.trim, a.min_frames)


if __name__ == "__main__":
    main()
