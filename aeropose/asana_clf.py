"""Asana recognition from per-person features (trained on YAR / your own labelled videos)."""
import re
from collections import deque
import numpy as np
from .features import FEATURE_NAMES, mirror_features


def normalize_key(name):
    return re.sub(r"[^a-z0-9]", "", str(name).lower())


def _make_model(max_iter, seed):
    from sklearn.ensemble import HistGradientBoostingClassifier   # handles NaN features natively
    return HistGradientBoostingClassifier(max_iter=max_iter, learning_rate=0.1, early_stopping=False, random_state=seed)


def train_classifier(X, y, groups=None, video_ids=None, n_splits=5, mirror=True, max_iter=150, seed=0, verbose=True):
    """Train with optional group-wise cross-validation (groups = participant ids -> tests on UNSEEN people).
    Returns (bundle, report). bundle is what AsanaClassifier.load() reads."""
    from sklearn.model_selection import GroupKFold, StratifiedKFold
    X, y = np.asarray(X, float), np.asarray(y)
    classes = sorted(set(y.tolist()))
    yi = np.array([classes.index(v) for v in y])
    report = {"classes": classes, "n_samples": int(len(y)), "cv": None}

    def fit(Xt, yt):
        if mirror:
            Xt, yt = np.vstack([Xt, mirror_features(Xt)]), np.concatenate([yt, yt])
        return _make_model(max_iter, seed).fit(Xt, yt)

    if groups is not None and len(set(groups)) >= 2:
        splits = list(GroupKFold(n_splits=min(n_splits, len(set(groups)))).split(X, yi, groups))
        kind = "group-wise (unseen participants)"
    else:
        splits = list(StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed).split(X, yi))
        kind = "RANDOM frame split (optimistic! frames of the same person leak between train and test)"
    accs, vaccs, conf = [], [], np.zeros((len(classes), len(classes)), int)
    for tr, te in splits:
        m = fit(X[tr], yi[tr])
        pred = m.predict(X[te])
        accs.append(float((pred == yi[te]).mean()))
        for a, b in zip(yi[te], pred):
            conf[a, b] += 1
        if video_ids is not None:                      # video-level accuracy by majority vote
            v = np.asarray(video_ids)[te]
            ok = [np.bincount(pred[v == vid]).argmax() == yi[te][v == vid][0] for vid in np.unique(v)]
            vaccs.append(float(np.mean(ok)))
        if verbose:
            print(f"  fold accuracy {accs[-1]:.3f}" + (f"   video-level {vaccs[-1]:.3f}" if vaccs else ""))
    per_class = {c: float(conf[i, i] / max(conf[i].sum(), 1)) for i, c in enumerate(classes)}
    report["cv"] = {"kind": kind, "frame_acc_mean": float(np.mean(accs)), "frame_acc_std": float(np.std(accs)),
                    "video_acc_mean": float(np.mean(vaccs)) if vaccs else None, "per_class_recall": per_class,
                    "confusion": conf.tolist()}
    model = fit(X, yi)
    bundle = {"model": model, "classes": classes, "feature_names": FEATURE_NAMES, "mirror_augmented": mirror}
    return bundle, report


class AsanaClassifier:
    def __init__(self, bundle):
        self.model, self.classes = bundle["model"], bundle["classes"]
        if list(bundle["feature_names"]) != list(FEATURE_NAMES):
            raise ValueError("Model was trained with a different feature set. Retrain it.")

    @classmethod
    def load(cls, path):
        import joblib
        return cls(joblib.load(path))

    def predict_proba(self, feat):
        p = np.zeros(len(self.classes))
        p[self.model.classes_] = self.model.predict_proba(np.asarray(feat, float)[None])[0]
        return p


class LabelSmoother:
    """Average class probabilities over the last `window` frames so labels do not flicker."""
    def __init__(self, window=20, min_conf=0.5):
        self.buf, self.min_conf = deque(maxlen=window), min_conf

    def update(self, probs):
        self.buf.append(probs)
        avg = np.mean(self.buf, axis=0)
        k = int(avg.argmax())
        return (k, float(avg[k])) if avg[k] >= self.min_conf else (None, float(avg[k]))
