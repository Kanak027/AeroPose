"""Audit a folder-per-asana video dataset (e.g. the YAR / YogNet 'Videos' folder).

Layout expected:  <root>/<Asana>/<1>.mp4, <2>.mp4, ...

What it produces in --out:
  manifest.csv        one row per video: size, fps, duration, readable?, MediaPipe coverage per joint angle, and EMPTY
                      participant/view columns for you to fill in (guess columns are provided, but VERIFY them)
  contact_<asana>.jpg a thumbnail sheet (middle frame of every video, numbered) so you can see who/what view each file is
  summary.txt         per-asana and per-guessed-view visibility summary

Usage:
  python tools/audit_dataset.py --root "D:/yar/Videos" --out audit --no-pose            # fast: metadata + contact sheets
  python tools/audit_dataset.py --root "D:/yar/Videos" --out audit --stride 5 --sample 8 # + MediaPipe on 8 videos/asana
  python tools/audit_dataset.py --root "D:/yar/Videos" --out audit --stride 5 --resume   # full run, restartable
IMPORTANT: copy the dataset to a normal local folder first. OneDrive 'online-only' files can fail or stall when read.
"""
import argparse, csv, os, re, sys, warnings
from pathlib import Path
import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
VIDEO_EXT = {".mp4", ".mov", ".avi", ".mkv", ".m4v", ".wmv", ".flv", ".mpg", ".mpeg", ".3gp", ".webm"}


def natural_key(p):
    m = re.match(r"(\d+)", p.stem)
    return (int(m.group(1)) if m else 10 ** 9, p.name.lower())


def video_meta(path):
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        return None, None
    fps = cap.get(cv2.CAP_PROP_FPS) or 0.0
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    meta = {"fps": round(fps, 2), "frames": n, "width": int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
            "height": int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)), "duration_s": round(n / fps, 1) if fps else 0.0}
    if n > 0:
        cap.set(cv2.CAP_PROP_POS_FRAMES, n // 2)
    ok, frame = cap.read()
    cap.release()
    return meta, (frame if ok else None)


def contact_sheet(items, out_path, cols=6, tw=240):
    th = int(tw * 9 / 16)
    rows = (len(items) + cols - 1) // cols
    sheet = np.full((rows * th, cols * tw, 3), 30, np.uint8)
    for i, (label, frame) in enumerate(items):
        r, c = divmod(i, cols)
        if frame is not None:
            sheet[r * th:(r + 1) * th, c * tw:(c + 1) * tw] = cv2.resize(frame, (tw, th))
        cv2.rectangle(sheet, (c * tw, r * th), (c * tw + 46, r * th + 22), (0, 0, 0), -1)
        cv2.putText(sheet, str(label), (c * tw + 4, r * th + 16), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 1)
    cv2.imwrite(str(out_path), sheet)


def main():
    warnings.simplefilter("ignore", RuntimeWarning)
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True); ap.add_argument("--out", default="audit")
    ap.add_argument("--stride", type=int, default=5); ap.add_argument("--no-pose", action="store_true")
    ap.add_argument("--sample", type=int, help="only run MediaPipe on the first N videos per asana")
    ap.add_argument("--asana", nargs="*", help="only these asana folders"); ap.add_argument("--resume", action="store_true")
    a = ap.parse_args()

    root, out = Path(a.root), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    cfg = None
    if not a.no_pose:
        from aeropose.config import Config, ANGLE_NAMES
        from aeropose.pose_extractor import extract_video
        from aeropose.pipeline import landmarks_to_features, coverage_report
        cfg = Config()
    else:
        from aeropose.config import ANGLE_NAMES

    manifest = out / "manifest.csv"
    done = {}
    if a.resume and manifest.exists():
        with open(manifest, newline="") as f:
            done = {r["file"]: r for r in csv.DictReader(f)}
    base_cols = ["asana", "file", "index", "readable", "fps", "frames", "duration_s", "width", "height",
                 "group_guess_by4", "view_guess_by4", "participant", "view", "detected_frac"]
    cols = base_cols + [f"cov_{n}" for n in ANGLE_NAMES]
    rows, skipped_ext = [], {}

    for adir in sorted(d for d in root.iterdir() if d.is_dir()):
        if adir.resolve() == out.resolve() or (a.asana and adir.name not in a.asana):
            continue
        files = []
        for p in adir.iterdir():
            if p.is_file():
                if p.suffix.lower() in VIDEO_EXT:
                    files.append(p)
                else:
                    skipped_ext[p.suffix.lower() or "(none)"] = skipped_ext.get(p.suffix.lower() or "(none)", 0) + 1
        files.sort(key=natural_key)
        thumbs = []
        print(f"{adir.name}: {len(files)} videos")
        for k, p in enumerate(files, 1):
            rel = str(p.relative_to(root))
            if rel in done:
                rows.append(done[rel]); continue
            meta, frame = video_meta(p)
            row = {c: "" for c in cols}
            row.update(asana=adir.name, file=rel, index=k, readable=int(meta is not None),
                       group_guess_by4=(k - 1) // 4 + 1, view_guess_by4=(k - 1) % 4 + 1)
            if meta:
                row.update(meta)
            thumbs.append((p.stem, frame))
            run_pose = (not a.no_pose) and meta and (a.sample is None or k <= a.sample)
            if run_pose:
                try:
                    d = extract_video(str(p), a.stride, cfg, progress=False)
                    feats = landmarks_to_features(d["world"], d["conf"], d["fps"], cfg)
                    row["detected_frac"] = round(float((d["conf"].max(axis=1) >= cfg.tau).mean()), 3)
                    for n, v in coverage_report(feats).items():
                        row[f"cov_{n}"] = round(v, 3)
                except Exception as e:
                    print(f"  pose failed for {rel}: {e}")
            rows.append(row)
            with open(manifest, "w", newline="") as f:          # incremental save so --resume works
                w = csv.DictWriter(f, fieldnames=cols); w.writeheader(); w.writerows(rows)
        if thumbs:
            contact_sheet(thumbs, out / f"contact_{adir.name}.jpg")

    with open(manifest, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols); w.writeheader(); w.writerows(rows)

    # ---------------- summary ----------------
    def num(r, c):
        try: return float(r[c])
        except (ValueError, KeyError, TypeError): return None
    L = [f"Videos found: {len(rows)}", f"Unreadable by OpenCV: {sum(1 for r in rows if str(r['readable']) == '0')}"]
    if skipped_ext:
        L.append(f"Files with non-video extensions skipped: {skipped_ext}")
    bad = [r["file"] for r in rows if str(r["readable"]) == "0"]
    if bad:
        L.append("Unreadable files (try re-encoding with ffmpeg: ffmpeg -i in.ext -c:v libx264 out.mp4):\n  " + "\n  ".join(bad[:30]))
    res = {(r["width"], r["height"]) for r in rows if r["width"] != ""}
    L.append(f"Resolutions seen: {sorted(res)}")
    L.append("\nPer asana (pose columns only where MediaPipe was run):")
    L.append(f"{'asana':<22}{'n':>4}{'mean s':>8}{'detected':>10}{'mean cov':>10}  weakest joint")
    for asana in sorted({r['asana'] for r in rows}):
        rs = [r for r in rows if r["asana"] == asana]
        dur = [x for x in (num(r, "duration_s") for r in rs) if x is not None]
        det = [x for x in (num(r, "detected_frac") for r in rs) if x is not None]
        covs = {n: [x for x in (num(r, f"cov_{n}") for r in rs) if x is not None] for n in ANGLE_NAMES}
        means = {n: float(np.mean(v)) for n, v in covs.items() if v}
        weak = min(means, key=means.get) if means else "-"
        L.append(f"{asana:<22}{len(rs):>4}{(np.mean(dur) if dur else 0):>8.1f}"
                 f"{(np.mean(det) if det else float('nan')):>10.2f}{(np.mean(list(means.values())) if means else float('nan')):>10.2f}  "
                 f"{weak} {means.get(weak, float('nan')):.2f}")
    L.append("\nBy guessed view position (index mod 4) - only meaningful if consecutive groups of 4 really are the 4 views:")
    for v in (1, 2, 3, 4):
        rs = [r for r in rows if str(r["view_guess_by4"]) == str(v)]
        m = [np.mean([x for x in (num(r, f"cov_{n}") for n in ANGLE_NAMES) if x is not None] or [np.nan]) for r in rs]
        L.append(f"  position {v}: n={len(rs)}  mean joint coverage={np.nanmean(m) if len(m) else float('nan'):.2f}")
    text = "\n".join(L)
    (out / "summary.txt").write_text(text)
    print("\n" + text)
    print(f"\nWrote {manifest}. Open the contact_*.jpg sheets, then fill the 'participant' and 'view' columns.")


if __name__ == "__main__":
    main()
