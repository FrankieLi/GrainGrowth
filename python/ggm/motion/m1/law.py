"""M1 held-out checks on exact beds: per-face laws fitted to estimated displacements and
curvatures, scored by leave-one-interval-out prediction against the groundtruth.

Laws (velocity per face f in interval k, kbar the mean of the two states' curvature):
- `curv+drive`: v = m kbar + c_f (m shared, c_f per face; the T1v driven law),
- `drive`:      v = c_f (constant speed per face),
- `trend`:      v = c_f + b_f (t_k - tbar) (per-face linear trend, long-time smoothness A4).
Each fold holds out interval k, fits the law to the other intervals' estimated rows by least
squares and predicts the held-out displacement d = dt v. Rows without a curvature value use
the face's training mean curvature (for `curv+drive`).
"""
from __future__ import annotations

import numpy as np

LAWS = ("curv+drive", "drive", "trend")


def design(law, face, k, kbar, t, faces, tbar):
    n, F = len(face), len(faces)
    pos = np.searchsorted(faces, face)
    cols = []
    if law == "curv+drive":
        cols.append(kbar[:, None])
    D = np.zeros((n, F))
    D[np.arange(n), pos] = 1
    cols.append(D)
    if law == "trend":
        T = np.zeros((n, F))
        T[np.arange(n), pos] = t - tbar
        cols.append(T)
    return np.hstack(cols)


def loio(face, k, t, dt, d_est, kbar_est, law: str):
    """Leave-one-interval-out predictions of the displacement for every row.

    face: (n,) face index; k: (n,) interval; t: (n,) interval mid time; dt: (n,) length;
    d_est: estimated displacement; kbar_est: estimated mean curvature (NaN allowed).
    Returns predicted displacement (NaN where the face has no training row) and the fitted
    shared m per fold (curv+drive only)."""
    face, k = np.asarray(face), np.asarray(k)
    pred = np.full(len(face), np.nan)
    ms = {}
    faces = np.unique(face)
    for kk in np.unique(k):
        tr = (k != kk) & np.isfinite(d_est)
        te = k == kk
        kb = np.asarray(kbar_est, float).copy()
        # fill missing curvature with the face's training mean
        for f in faces:
            s = face == f
            have = s & tr & np.isfinite(kb)
            fill = np.nanmean(kb[have]) if have.any() else 0.0
            kb[s & ~np.isfinite(kb)] = fill
        tbar = np.mean(np.unique(t[tr]))
        Xtr = design(law, face[tr], k[tr], kb[tr], t[tr], faces, tbar)
        ytr = d_est[tr] / dt[tr]
        keep_cols = np.abs(Xtr).sum(0) > 0
        beta = np.linalg.lstsq(Xtr[:, keep_cols], ytr, rcond=None)[0]
        Xte = design(law, face[te], k[te], kb[te], t[te], faces, tbar)[:, keep_cols]
        known = np.isin(face[te], np.unique(face[tr]))
        p = Xte @ beta * dt[te]
        p[~known] = np.nan
        pred[te] = p
        if law == "curv+drive":
            ms[int(kk)] = float(beta[0])
    return pred, ms
