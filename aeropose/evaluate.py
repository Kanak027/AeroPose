"""Experiments from survey Sec. VIII-E / IX-F: controlled landmark suppression and speed variation."""
import numpy as np
from .config import Config, ANGLE_DEFS
from .angles import angle_sequence
from .baselines import METHODS
from .dtw_align import reliability, cost_matrix, dtw


def suppress(world, conf, joints, gap_len, n_gaps, rng, noise=0.08):
    """Simulate occlusion on a clip where joints are confidently detected: for random windows, mark 2 random
    joints low-confidence and corrupt their measurement (what a real estimator tends to output)."""
    T = len(world)
    mask = np.zeros(world.shape[:2], bool)
    for _ in range(n_gaps):
        s = rng.integers(10, max(11, T - gap_len - 1))
        js = rng.choice(joints, size=2, replace=False)
        mask[s:s + gap_len, js] = True
    z, c = world.copy(), np.ones_like(conf)
    z[mask] += rng.normal(0, noise, size=(mask.sum(), 3))
    c[mask] = 0.1
    return z, c, mask


def occlusion_experiment(world, conf, fps, cfg=None, joints=(13, 14, 15, 16, 25, 26, 27, 28),
                         gap_lens=(5, 10, 20, 40), n_gaps=6, seed=0):
    cfg = cfg or Config()
    ok = (conf >= cfg.tau).all(axis=1) & np.isfinite(world).all(axis=(1, 2))
    world, conf = world[ok], conf[ok]          # keep only fully confident frames as pseudo ground truth
    rng = np.random.default_rng(seed)
    zeros = np.zeros(world.shape[:2], int)
    th_gt, _ = angle_sequence(world, zeros)
    A = np.array([d[0] for d in ANGLE_DEFS.values()]); J = np.array([d[1] for d in ANGLE_DEFS.values()])
    B = np.array([d[2] for d in ANGLE_DEFS.values()])
    rows = []
    for L in gap_lens:
        z, c, mask = suppress(world, conf, np.array(joints), L, n_gaps, rng)
        amask = mask[:, A] | mask[:, J] | mask[:, B]
        for name, fn in METHODS.items():
            P = fn(z, c, fps, cfg)
            lm = np.linalg.norm(P - world, axis=-1)[mask]
            th, _ = angle_sequence(P, zeros)
            ang = np.abs(th - th_gt)[amask]
            rows.append((L, name, 100 * float(np.sqrt(np.nanmean(lm ** 2))), float(np.nanmean(ang))))
    return rows


def print_occlusion(rows, fps):
    print("\nOcclusion recovery (error vs. original estimates, NOT anatomical ground truth)")
    print(f"{'gap(frames)':>11} {'gap(s)':>7} {'method':<11} {'landmark RMSE(cm)':>18} {'angle MAE(deg)':>15}")
    for L, m, lm, ang in rows:
        print(f"{L:>11} {L / fps:>7.2f} {m:<11} {lm:>18.2f} {ang:>15.2f}")


def time_warp(theta, factor, wobble=0.3, noise=2.0, seed=0):
    """Synthetic 'same movement, different speed': uniform stretch + non-linear tempo variation."""
    rng = np.random.default_rng(seed)
    M = len(theta)
    N = int(M * factor)
    u = np.linspace(0, 1, N)
    uw = np.clip(u + wobble * np.sin(2 * np.pi * u) / (2 * np.pi), 0, 1) * (M - 1)
    out = np.stack([np.interp(uw, np.arange(M), np.nan_to_num(theta[:, k])) for k in range(theta.shape[1])], 1)
    return out + rng.normal(0, noise, out.shape)


def speed_experiment(r_theta, r_status, cfg=None, factors=(0.7, 0.85, 1.0, 1.25, 1.5)):
    """Same movement at different speeds should score ~perfect. Compare equal-index, linear-resample, DTW."""
    cfg = cfg or Config()
    w = cfg.weights_array()
    rr = reliability(r_status, r_theta, cfg)
    rows = []
    for f in factors:
        u = time_warp(r_theta, f)
        n = min(len(u), len(r_theta))
        eq = np.nanmean(np.abs(u[:n] - r_theta[:n]))
        idx = np.linspace(0, len(u) - 1, len(r_theta))
        lin = np.nanmean(np.abs(np.stack([np.interp(idx, np.arange(len(u)), u[:, k]) for k in range(u.shape[1])], 1) - r_theta))
        C = cost_matrix(u, np.ones_like(u), r_theta, rr, w, cfg.missing_penalty)
        path, _ = dtw(C, cfg.dtw_band, cfg.step_penalty)
        dtw_dev = np.nanmean(np.abs(u[path[:, 0]] - r_theta[path[:, 1]]))
        rows.append((f, float(eq), float(lin), float(dtw_dev)))
    return rows


def print_speed(rows):
    print("\nSpeed-variation experiment: mean |angle deviation| (deg) for an identical movement (ideal ~ noise floor)")
    print(f"{'speed x':>8} {'equal-index':>12} {'linear-resample':>16} {'DTW':>8}")
    for f, a, b, c in rows:
        print(f"{f:>8.2f} {a:>12.1f} {b:>16.1f} {c:>8.1f}")
