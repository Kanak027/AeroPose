"""3D joint angles (survey Eq. 4) with measured / predicted / unreliable tracking."""
import numpy as np
from .config import ANGLE_DEFS, UNRELIABLE


def angle_sequence(P, S, defs=ANGLE_DEFS, min_len=1e-4):
    """P: (T,33,3) positions, S: (T,33) landmark status.
    Returns theta (T,K) in degrees (NaN if invalid) and angle status (T,K) = worst of its 3 landmarks."""
    names = list(defs)
    A = np.array([defs[n][0] for n in names]); J = np.array([defs[n][1] for n in names])
    B = np.array([defs[n][2] for n in names])
    with np.errstate(invalid="ignore", divide="ignore"):
        pa, pb = P[:, A] - P[:, J], P[:, B] - P[:, J]
        na, nb = np.linalg.norm(pa, axis=-1), np.linalg.norm(pb, axis=-1)
        valid = np.isfinite(na) & np.isfinite(nb) & (na > min_len) & (nb > min_len)
        cos = np.clip((pa * pb).sum(-1) / (na * nb + 1e-12), -1.0, 1.0)   # clip: avoid arccos domain error
        theta = np.degrees(np.arccos(cos))
    theta[~valid] = np.nan
    st = np.maximum.reduce([S[:, A], S[:, J], S[:, B]])
    st[~valid] = UNRELIABLE
    return theta, st
