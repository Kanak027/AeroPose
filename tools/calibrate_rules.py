"""Step 4: learn per-asana joint-angle ranges from the dataset (one median per video) and write rules_calibrated.json.

  python tools/calibrate_rules.py --features features --out aeropose/data/rules_calibrated.json

ASSUMPTION: the recorded performances are (mostly) correct. Spot-check videos and review the numbers with an instructor.
"""
import argparse, json, sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from aeropose.rules import calibrate_rules   # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", default="features"); ap.add_argument("--out", default="aeropose/data/rules_calibrated.json")
    ap.add_argument("--margin", type=float, default=8.0); ap.add_argument("--min-videos", type=int, default=8)
    ap.add_argument("--pct", type=float, nargs=2, default=[10, 90])
    a = ap.parse_args()
    d = np.load(Path(a.features) / "features_all.npz", allow_pickle=False)
    by = {}
    for asana in sorted(set(d["video_asana"].tolist())):
        by[asana] = d["video_median"][d["video_asana"] == asana]
    rules = calibrate_rules(by, tuple(a.pct), a.margin, a.min_videos)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    json.dump(rules, open(a.out, "w"), indent=2)
    print(f"Wrote {a.out}")
    for k, v in rules["asanas"].items():
        print(f"  {k}: {len(v['checks'])} joint ranges, e.g. " + "; ".join(
            f"{c['feature']} [{c['lo']:.0f}, {c['hi']:.0f}]" for c in v["checks"][:3]))


if __name__ == "__main__":
    main()
