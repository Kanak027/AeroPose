"""Real-time webcam assessment: Kalman gating -> 3D angles -> streaming DTW -> per-joint feedback overlay."""
import time
import numpy as np
import cv2
from ..config import Config, ANGLE_NAMES, CONNECTIONS, MEASURED, PREDICTED
from ..pose_extractor import PoseExtractor
from ..kalman_gate import GatedKalman
from ..angles import angle_sequence
from ..dtw_align import reliability, StreamingDTW
from ..pipeline import load_features
from ..scoring import assess, format_report, advice, severity
from .. import db

COL = {0: (0, 200, 0), 1: (0, 165, 255), 2: (0, 0, 255)}   # BGR: measured green, predicted orange, unreliable red


def run_live(ref_path, cam=0, cfg=None, user="default", exercise="exercise", db_path=None, model_path=None):
    cfg = cfg or Config()
    ref = load_features(ref_path)
    r_theta, r_status = ref["theta"], ref["status"]
    r_rel = reliability(r_status, r_theta, cfg)
    w = cfg.weights_array()
    sdtw = StreamingDTW(r_theta, r_rel, w, cfg.missing_penalty, step_pen=cfg.step_penalty)
    ext = PoseExtractor(model_path, cfg)
    cap = cv2.VideoCapture(cam)
    kf = GatedKalman.from_config(cfg, 33, 30.0)
    t0 = last = time.monotonic()
    dt_ema, smooth = 1 / 30, np.zeros(len(ANGLE_NAMES))
    rec_theta, rec_status = [], []
    print("Press 'q' to finish and score the session, 'r' to restart.")
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        now = time.monotonic()
        dt_ema = 0.9 * dt_ema + 0.1 * max(now - last, 1e-3)
        last = now
        kf.set_dt(dt_ema)
        fp = ext.process(frame, (now - t0) * 1000)
        if fp is None:
            world, conf, img = np.full((33, 3), np.nan), np.zeros(33), None
        else:
            world, conf, img = fp.world, fp.conf, fp.image
        pos, lst = kf.step(world, conf)
        th, ast = angle_sequence(pos[None], lst[None])
        th, ast = th[0], ast[0]
        rel = reliability(ast[None], th[None], cfg)[0]
        j, ncost = sdtw.push(th, rel)
        rec_theta.append(th); rec_status.append(ast)

        signed = np.nan_to_num(th) - r_theta[j]
        wt = rel * r_rel[j] * (w > 0)
        smooth = np.where(wt > 0, 0.7 * smooth + 0.3 * np.abs(signed), smooth)
        lines = []
        for k in np.argsort(-smooth):
            if wt[k] > 0 and smooth[k] >= cfg.tol_deg and len(lines) < 3:
                txt = advice(ANGLE_NAMES[k], signed[k], smooth[k])
                lines.append(txt + (" (low conf)" if ast[k] == PREDICTED else ""))
        if img is not None:                    # colour each landmark by its angle-pipeline status
            h, wd = frame.shape[:2]
            pts = (img * [wd, h]).astype(int)
            for a, b in CONNECTIONS:
                cv2.line(frame, tuple(pts[a]), tuple(pts[b]), (255, 255, 255), 2)
            for n in (11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28):
                cv2.circle(frame, tuple(pts[n]), 6, COL[int(lst[n])], -1)
        cv2.putText(frame, f"ref progress {100 * j / len(r_theta):.0f}%  match cost {ncost:.1f}", (10, 25),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)
        for n, t in enumerate(lines or ["Looking good"]):
            cv2.putText(frame, t, (10, 55 + 28 * n), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 255), 2)
        cv2.imshow("AeroPose", frame)
        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        if key == ord("r"):
            sdtw.reset(); rec_theta.clear(); rec_status.clear(); kf.reset()
    cap.release(); cv2.destroyAllWindows()
    if len(rec_theta) > 10:
        rep = assess(np.array(rec_theta), np.array(rec_status), r_theta, r_status, cfg)
        print(format_report(rep))
        if db_path:
            db.save_session(db_path, user, exercise, rep)
        return rep
