# AeroPose – occlusion-resilient yoga assessment (BE project)

Pipeline: webcam/video -> MediaPipe 3D world landmarks + visibility -> confidence-gated Kalman
-> 3D joint angles (+ measured/predicted/unreliable flags) -> DTW alignment to instructor reference
-> per-joint / per-phase scores -> uncertainty-aware feedback -> SQLite history.

## Setup
Tested with Python 3.11.9 on Windows:

    py -3.11 -m venv .venv
    .\.venv\Scripts\Activate.ps1
    python -m pip install --upgrade pip
    python -m pip install -r requirements.txt
    python selftest.py
    python selftest_multi.py

The pose model (~9 MB) auto-downloads to ./models on first use. Record your MediaPipe version
(`pip show mediapipe`) in your paper: the survey requires documenting API version and confidence field.
The sample asana classifier is provided at `models/yognet_sample_asana_clf.joblib`. It was trained
on a small sample and is for pipeline testing, not final accuracy claims.

## Usage
    python -m aeropose.cli reference --video instructor_tree_pose.mp4 --out refs/tree.npz
    python -m aeropose.cli assess    --ref refs/tree.npz --video me.mp4 --db aeropose.db --user kanak --exercise tree
    python -m aeropose.cli live      --ref refs/tree.npz --db aeropose.db --user kanak
    python -m aeropose.cli history   --db aeropose.db --user kanak

## Experiments for the paper
    python -m aeropose.cli extract  --video clip_good_visibility.mp4 --out lm.npz
    python -m aeropose.cli evaluate --landmarks lm.npz --ref refs/tree.npz

## Multi-view assessment (v5)
    python -m aeropose.cli assess --ref refs/bhuj_front.npz refs/bhuj_side.npz \
        --video learner_front.mp4 learner_side.mp4 --views front side --exercise Bhujangasana
Every (learner video, reference) pair is assessed, then each joint is fused with weights that favour views in which
the joint was well seen. Views that disagree by more than `view_disagree_deg` are flagged, not averaged away.
Web app: `streamlit run demo_app.py`

## Auditing a dataset (tools/audit_dataset.py)
    python tools/audit_dataset.py --root "D:/yar/Videos" --out audit --no-pose
    python tools/audit_dataset.py --root "D:/yar/Videos" --out audit --stride 5 --sample 8
Produces manifest.csv, per-asana contact sheets and summary.txt (see the script docstring).

## Multi-person demo (the YogNet-style demo video)
Step 1-2 (works now, no training): boxes + tracking + rule corrections for a chosen asana
    python -m aeropose.cli multi --video two_people.mp4 --out annotated.mp4 --asana Tadasana
    streamlit run multi_demo_app.py
The command-line `multi` run prints input metadata, model status, progress every 5%,
and the final annotated output path before printing the JSON summary.
To use automatic asana detection in the web app, copy the sample classifier to the expected name:
    Copy-Item models\yognet_sample_asana_clf.joblib models\asana_clf.joblib
    streamlit run multi_demo_app.py
Step 3 (needs YAR dataset): auto-detect the asana
    python tools/audit_dataset.py --root "D:/yar/Videos" --out audit --no-pose
    python tools/build_features.py --root "D:/yar/Videos" --out features --stride 5 --resume
    python tools/train_asana_classifier.py --features features --manifest audit/manifest.csv
Step 4: data-driven correction ranges
    python tools/calibrate_rules.py --features features

The included YogNet videos use the same folder-per-asana layout. A small smoke-test
training run (two videos per asana) is:
    python tools/build_features.py --root "Data for YogNet A Two-Stream Network for Realtime Multiperson Yoga Action Recognition and Posture Correction/YogNet-Videos Dataset/Videos" --out features_yognet_sample --stride 10 --sample 2
    python tools/train_asana_classifier.py --features features_yognet_sample --out models/yognet_sample_asana_clf.joblib --folds 2 --min-videos 2

This sample is a pipeline check only: without a participant manifest the report uses a
random frame split, so its accuracy is optimistic and must not be reported as
unseen-participant performance. For the report, run the full extraction with
`--resume`, fill `audit/manifest.csv`, and train with `--manifest`.
Tests: python selftest.py && python selftest_multi.py
