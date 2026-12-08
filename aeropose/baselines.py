"""Causal baselines the Kalman predictor must beat (survey Sec. VIII-B)."""
import numpy as np
from .kalman_gate import GatedKalman


def raw(z, conf, fps, cfg):
    """Unmodified estimator output (what you get with no occlusion handling)."""
    return z.copy()


def hold_last(z, conf, fps, cfg):
    out = z.copy()
    last = z[0].copy()
    for t in range(len(z)):
        bad = conf[t] < cfg.tau
        out[t, bad] = last[bad]
        last = np.where(bad[:, None], last, z[t])
    return out


def poly_predict(z, conf, fps, cfg, order=2, k=10):
    """Fit a low-order polynomial to the last k confident samples and extrapolate."""
    T, N, _ = z.shape
    out = z.copy()
    hist = [[] for _ in range(N)]            # (t, xyz) of confident samples
    for t in range(T):
        for n in range(N):
            if conf[t, n] >= cfg.tau:
                hist[n].append((t, z[t, n]))
            else:
                h = hist[n][-k:]
                if len(h) >= order + 1:
                    ts = np.array([a for a, _ in h], float)
                    xs = np.array([b for _, b in h])
                    out[t, n] = [np.polyval(np.polyfit(ts, xs[:, ax], order), t) for ax in range(3)]
                elif h:
                    out[t, n] = h[-1][1]
    return out


def kalman(z, conf, fps, cfg):
    kf = GatedKalman.from_config(cfg, z.shape[1], fps)
    out = np.empty_like(z)
    for t in range(len(z)):
        out[t], _ = kf.step(z[t], conf[t])
    return out


METHODS = {"raw": raw, "hold_last": hold_last, "poly2": poly_predict, "kalman_cv": kalman}
