"""Versioned builds: a manifest fully names a model version, and build()
turns a manifest into a deployed model (preprocessing + estimator + threshold).

The version id is the SHA-256 of the canonical manifest, so two builds with
the same id must give the same outputs (the 'repro' check tests this)."""
import hashlib
import json

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def canon(obj):
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), default=str)


def sha(obj):
    return hashlib.sha256(canon(obj).encode()).hexdigest()


def row_hashes(X):
    """One hash per raw record (values rounded to 6 significant digits)."""
    vals = X.round(6).to_numpy()
    return np.array([hashlib.sha256("|".join(repr(float(v)) for v in r).encode()).hexdigest()[:16] for r in vals])


# ------------------------------------------------------------ preprocessing
def preprocess(spec, X):
    """spec: {'scale': {col: factor}, 'swap': [a, b] or None, 'fill_missing': None|value}.
    This is the inference-time data path between a site's feed and the model."""
    Z = X.copy()
    for c, f in (spec.get("scale") or {}).items():
        Z[c] = Z[c] * f
    sw = spec.get("swap")
    if sw:
        a, b = sw
        Z[[a, b]] = Z[[b, a]].to_numpy()
    if spec.get("fill_missing") is not None:
        Z = Z.fillna(spec["fill_missing"])
    return Z


CLEAN = {"scale": {}, "swap": None, "fill_missing": None}


# ------------------------------------------------------------ estimators
def make_estimator(family, seed):
    if family == "hgb":
        return HistGradientBoostingClassifier(max_iter=200, learning_rate=0.06,
                                              max_leaf_nodes=15, l2_regularization=1.0, min_samples_leaf=30,
                                              max_features=0.7, random_state=seed)
    if family == "rf":
        return RandomForestClassifier(n_estimators=300, min_samples_leaf=3, n_jobs=1,
                                      random_state=seed)
    if family == "logreg":
        return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                             LogisticRegression(max_iter=2000))
    raise ValueError(family)


def build(manifest, X, y):
    """manifest keys: family, seed, train_idx, val_idx, sens_target,
    train_pipe (used to fit), infer_pipe (used when deployed),
    oversample_pos, label_flip (training records whose label is recorded as
    0 although it is 1: a planted labelling fault).

    The operating threshold is set from 3-fold out-of-fold scores on the
    development records, using the labels as recorded (so a labelling fault
    reaches the threshold too), then the model is refit on all of them."""
    if manifest.get("threshold_rule") == "holdout":
        return _build_holdout(manifest, X, y)
    seed = manifest["seed"]
    idx = np.array(sorted(set(manifest["train_idx"]) | set(manifest["val_idx"])))
    yr = y[idx].copy()
    flip = manifest.get("label_flip") or []
    if len(flip):
        yr[np.isin(idx, flip)] = 0
    Xr = preprocess(manifest["train_pipe"], X.iloc[idx]).to_numpy()
    k = manifest.get("oversample_pos", 1)

    def fit(rows):
        Xa, ya = Xr[rows], yr[rows]
        if k > 1:
            pidx = np.where(ya == 1)[0]
            rep = np.concatenate([np.arange(len(rows))] + [pidx] * (k - 1))
            Xa, ya = Xa[rep], ya[rep]
        est = make_estimator(manifest["family"], seed)
        est.fit(Xa, ya)
        return est

    rs = np.random.RandomState(0 if seed is None else seed)
    folds = np.zeros(len(idx), int)
    for cls in (0, 1):
        w = np.where(yr == cls)[0]
        folds[w] = rs.permutation(len(w)) % 3
    oof = np.zeros(len(idx))
    for f in range(3):
        est = fit(np.where(folds != f)[0])
        oof[folds == f] = est.predict_proba(Xr[folds == f])[:, 1]
    ps = np.sort(oof[yr == 1])[::-1]
    kk = int(np.ceil(manifest["sens_target"] * len(ps))) - 1
    thr = ps[max(kk, 0)]
    est = fit(np.arange(len(idx)))
    return Deployed(est, thr, manifest["infer_pipe"], manifest)


def _build_holdout(manifest, X, y):
    """Fit on the training records only and set the threshold on the
    validation records' scores from that same model, using the labels as
    recorded (a planted labelling fault reaches the threshold too). Used
    for the larger readmission data, where validation holds hundreds of
    positives."""
    seed = manifest["seed"]
    tr, va = np.array(manifest["train_idx"]), np.array(manifest["val_idx"])
    flip = manifest.get("label_flip") or []
    ytr, yva = y[tr].copy(), y[va].copy()
    if len(flip):
        ytr[np.isin(tr, flip)] = 0
        yva[np.isin(va, flip)] = 0
    Xtr = preprocess(manifest["train_pipe"], X.iloc[tr]).to_numpy()
    k = manifest.get("oversample_pos", 1)
    if k > 1:
        pidx = np.where(ytr == 1)[0]
        rep = np.concatenate([np.arange(len(tr))] + [pidx] * (k - 1))
        Xtr, ytr = Xtr[rep], ytr[rep]
    est = make_estimator(manifest["family"], seed)
    est.fit(Xtr, ytr)
    pv = est.predict_proba(preprocess(manifest["train_pipe"], X.iloc[va]).to_numpy())[:, 1]
    ps = np.sort(pv[yva == 1])[::-1]
    kk = int(np.ceil(manifest["sens_target"] * len(ps))) - 1
    return Deployed(est, ps[max(kk, 0)], manifest["infer_pipe"], manifest)


class Deployed:
    def __init__(self, est, thr, pipe, manifest):
        self.est, self.thr, self.pipe, self.manifest = est, thr, pipe, manifest

    def predict(self, Xraw):
        p = self.est.predict_proba(preprocess(self.pipe, Xraw).to_numpy())[:, 1]
        return {"p": p, "yhat": (p >= self.thr).astype(int)}

    def features(self, Xraw):
        return preprocess(self.pipe, Xraw)
