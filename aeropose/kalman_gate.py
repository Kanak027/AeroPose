"""Confidence-gated constant-velocity Kalman predictor (survey Eqs. 1-3), vectorised over joints.

Three regimes per landmark and frame:
  conf >= tau            -> trusted measurement update            (status MEASURED)
  soft_tau <= conf < tau -> measurement used with inflated noise  (status PREDICTED = low confidence)
  conf < soft_tau        -> update skipped, state extrapolated    (PREDICTED for <= max_gap, then UNRELIABLE)
Causal: uses only past/current frames, so it works on a live stream.
"""
import numpy as np
from .config import MEASURED, PREDICTED, UNRELIABLE


class GatedKalman:
    def __init__(self, n_joints=33, fps=30.0, tau=0.5, max_gap_s=0.5, sigma_a=3.0, sigma_z=0.03,
                 vel_decay=0.85, soft_tau=0.2, soft_power=2.0):
        self.n, self.tau, self.max_gap_s = n_joints, tau, max_gap_s
        self.soft_tau, self.soft_power = min(soft_tau, tau), soft_power
        self.sigma_a, self.R, self.decay = sigma_a, sigma_z ** 2, vel_decay
        self.set_dt(1.0 / fps)
        self.reset()

    @classmethod
    def from_config(cls, cfg, n_joints=33, fps=30.0):
        return cls(n_joints, fps, cfg.tau, cfg.max_gap_s, cfg.sigma_a, cfg.sigma_z, cfg.vel_decay,
                   cfg.soft_tau, cfg.soft_power)

    def set_dt(self, dt):
        """Call every frame in live mode if the frame interval varies."""
        self.dt = float(dt)
        dt, q = self.dt, self.sigma_a ** 2
        self.F = np.array([[1, dt], [0, 1.0]])
        self.Q = q * np.array([[dt ** 4 / 4, dt ** 3 / 2], [dt ** 3 / 2, dt ** 2]])
        self.max_gap = max(1, int(round(self.max_gap_s / dt)))

    def reset(self):
        n = self.n
        self.pos = np.full((n, 3), np.nan)
        self.vel = np.zeros((n, 3))
        self.P = np.tile(np.eye(2), (n, 1, 1))
        self.init = np.zeros(n, bool)
        self.gap = np.zeros(n, int)

    def step(self, z, conf):
        """z: (N,3) measurements (NaN allowed); conf: (N,). Returns (positions (N,3), status (N,))."""
        z, conf = np.asarray(z, float), np.asarray(conf, float)
        finite = np.isfinite(z).all(axis=1)
        hard = (conf >= self.tau) & finite
        soft = (conf >= self.soft_tau) & (conf < self.tau) & finite
        use = hard | soft
        Rn = np.where(hard, self.R, self.R * (self.tau / np.maximum(conf, 1e-3)) ** self.soft_power)
        ini = self.init.copy()

        # predict (Eq. 2)
        if ini.any():
            self.pos[ini] += self.dt * self.vel[ini]
            self.P[ini] = self.F @ self.P[ini] @ self.F.T + self.Q
        self.vel[ini & ~use] *= self.decay          # damp drift while no measurement

        # measurement update (Eq. 3) with per-joint noise
        upd = ini & use
        if upd.any():
            P = self.P[upd]
            S = P[:, 0, 0] + Rn[upd]
            K0, K1 = P[:, 0, 0] / S, P[:, 1, 0] / S
            innov = z[upd] - self.pos[upd]
            self.pos[upd] += K0[:, None] * innov
            self.vel[upd] += K1[:, None] * innov
            Pn = P.copy()
            Pn[:, 0, 0] = (1 - K0) * P[:, 0, 0]
            Pn[:, 0, 1] = (1 - K0) * P[:, 0, 1]
            Pn[:, 1, 0] = P[:, 1, 0] - K1 * P[:, 0, 0]
            Pn[:, 1, 1] = P[:, 1, 1] - K1 * P[:, 0, 1]
            self.P[upd] = Pn

        new = ~ini & use
        if new.any():
            self.pos[new] = z[new]
            self.vel[new] = 0.0
            self.P[new] = np.array([np.diag([r, 1.0]) for r in Rn[new]])
            self.init[new] = True

        self.gap = np.where(use, 0, self.gap + 1)
        status = np.where(hard, MEASURED,
                 np.where(soft, PREDICTED, np.where(self.gap <= self.max_gap, PREDICTED, UNRELIABLE)))
        status[~self.init] = UNRELIABLE
        return self.pos.copy(), status.astype(int)
