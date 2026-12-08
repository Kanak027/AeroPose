"""DTW over joint-angle vectors: offline (banded) and streaming (open-end) versions.

Step pattern is 'symmetric2' (diagonal step counts double) so a cost can be normalised by (N+M)
and the open-end argmin in streaming mode is not biased toward short reference prefixes.
Samples are weighted by reliability: measured=1, predicted=cfg.predicted_weight, unreliable=0.
"""
import numpy as np
from .config import MEASURED, PREDICTED


def reliability(status, theta, cfg):
    r = np.where(status == MEASURED, 1.0, np.where(status == PREDICTED, cfg.predicted_weight, 0.0))
    return np.where(np.isfinite(theta), r, 0.0)


def cost_matrix(A, RA, B, RB, w, penalty):
    """Local distance between every learner frame (A) and reference frame (B): reliability-weighted
    mean absolute angle difference over the joints usable in both."""
    A0, B0 = np.nan_to_num(A), np.nan_to_num(B)
    N, M = len(A), len(B)
    C = np.empty((N, M))
    for s in range(0, N, 64):
        a, ra = A0[s:s + 64, None, :], RA[s:s + 64, None, :]
        W = ra * RB[None] * w
        num = (W * np.abs(a - B0[None])).sum(-1)
        den = W.sum(-1)
        C[s:s + 64] = np.where(den > 1e-9, num / np.maximum(den, 1e-9), penalty)
    return C


def dtw(C, band=0.35, step_pen=0.0):
    """Banded DTW. Returns path (P,2) of (learner_idx, ref_idx) and length-normalised cost."""
    N, M = C.shape
    r = int(max(band * max(N, M), abs(N - M) + 1))
    D = np.full((N + 1, M + 1), np.inf)
    D[0, 0] = 0.0
    for i in range(1, N + 1):
        c0 = i * M / N
        lo, hi = max(1, int(np.floor(c0 - r))), min(M, int(np.ceil(c0 + r)))
        Di, Dp, Ci = D[i], D[i - 1], C[i - 1]
        for j in range(lo, hi + 1):
            c = Ci[j - 1]
            Di[j] = min(Dp[j] + c + step_pen, Di[j - 1] + c + step_pen, Dp[j - 1] + 2 * c)
    i, j = N, M
    path = [(i - 1, j - 1)]
    while i > 1 or j > 1:
        cands = [(D[i - 1, j - 1], i - 1, j - 1), (D[i - 1, j], i - 1, j), (D[i, j - 1], i, j - 1)]
        _, i, j = min(cands, key=lambda x: x[0])      # ties -> diagonal
        path.append((i - 1, j - 1))
    return np.array(path[::-1]), D[N, M] / (N + M)


def warping_measure(path, N, M):
    """Simple timing descriptors (a proxy in the spirit of [12], not the exact TAM of Folgado et al.).
    off_diagonal: fraction of non-diagonal steps; mean_offset: mean |i/N - j/M| (0 = same timing)."""
    steps = np.diff(path, axis=0)
    off = float(np.mean(~((steps[:, 0] == 1) & (steps[:, 1] == 1)))) if len(steps) else 0.0
    offset = float(np.mean(np.abs(path[:, 0] / max(N - 1, 1) - path[:, 1] / max(M - 1, 1))))
    return {"tempo_ratio": N / M, "off_diagonal": off, "mean_offset": offset}


class StreamingDTW:
    """Open-end DTW: learner frames arrive one at a time, reference is fully known.
    push() returns the estimated reference frame index for the newest learner frame."""

    def __init__(self, ref_theta, ref_rel, weights, penalty=15.0, start_frac=0.15,
                 ahead=None, back=None, step_pen=0.0):
        self.step_pen = step_pen
        self.B = np.nan_to_num(ref_theta)
        self.RB = ref_rel
        self.w, self.pen = weights, penalty
        self.M = len(self.B)
        self.start_win = max(3, int(start_frac * self.M))
        self.ahead = ahead or max(10, int(0.10 * self.M))
        self.back = back or max(5, int(0.05 * self.M))
        self.reset()

    def reset(self):
        self.i, self.prev, self.j_est, self.ncost = 0, None, 0, 0.0

    def _cost_row(self, theta, rel):
        W = rel[None] * self.RB * self.w
        num = (W * np.abs(np.nan_to_num(theta)[None] - self.B)).sum(-1)
        den = W.sum(-1)
        return np.where(den > 1e-9, num / np.maximum(den, 1e-9), self.pen)

    def push(self, theta, rel):
        c = self._cost_row(theta, rel)
        M = self.M
        Dn = np.full(M, np.inf)
        if self.i == 0:
            hi = min(M - 1, self.start_win)
            Dn[0] = 2 * c[0]
            for j in range(1, hi + 1):
                Dn[j] = Dn[j - 1] + c[j] + self.step_pen
            lo = 0
        else:
            lo, hi = max(0, self.j_est - self.back), min(M - 1, self.j_est + self.ahead)
            Dp = self.prev
            for j in range(lo, hi + 1):
                best = Dp[j] + c[j] + self.step_pen
                if j > 0:
                    best = min(best, Dp[j - 1] + 2 * c[j])
                    best = min(best, Dn[j - 1] + c[j] + self.step_pen)
                Dn[j] = best
        js = np.arange(lo, hi + 1)
        norm = Dn[lo:hi + 1] / ((self.i + 1) + (js + 1))
        if np.isfinite(norm).any():
            k = int(np.nanargmin(norm))
            self.j_est, self.ncost = int(js[k]), float(norm[k])
        self.prev = Dn
        self.i += 1
        return self.j_est, self.ncost
