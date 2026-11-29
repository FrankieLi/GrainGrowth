"""MR6: learned gap prediction.

For every voxel of a gap between two seen layers, keep the K grains with the smallest
cubic cap-3 field (candidates). For each candidate store raw clipped, blurred 2D signed
distances at the four nearest seen layers for several (cap, sigma) settings. A score per
candidate is learned (softmax over candidates, cross-entropy) on gaps outside the A/B
crop; the voxel takes the best-scoring candidate.

Reads only the layers passed as `seen`; targets are used for training only.
"""
from __future__ import annotations

import numpy as np
from scipy import ndimage, optimize

import os, json as _json
SETTINGS = [tuple(x) for x in _json.loads(os.environ.get("ZL_SETTINGS", "[[1,0.8],[3,0.8],[3,2.0]]"))]  # (cap, sigma) voxels
RANK = 1                                           # setting used to rank candidates
K = 5


def _sd(mask):
    return ndimage.distance_transform_edt(~mask) - ndimage.distance_transform_edt(mask) \
        + np.where(mask, 0.5, -0.5)


def candidates(seen: np.ndarray, k: int = K, a: float = 0.1):
    """seen (n, ny, nx) labels. Returns lab (n-1, ny, nx, k) (-1 = empty slot) and
    raw (n-1, ny, nx, k, S, 4): field of the candidate at seen layers i-1, i, i+1, i+2."""
    n, ny, nx = seen.shape
    S = len(SETTINGS)
    bv = np.full((n - 1, ny, nx, k), np.inf, np.float32)
    bl = np.full((n - 1, ny, nx, k), -1, np.int32)
    br = np.zeros((n - 1, ny, nx, k, S, 4), np.float32)
    pad = int(max(c + 3 * s for c, s in SETTINGS)) + 2
    objs = ndimage.find_objects(seen)
    labels = [(i + 1, s) for i, s in enumerate(objs) if s is not None]
    if (seen == 0).any():
        labels.append((0, (slice(0, n), slice(0, ny), slice(0, nx))))
    for g, sl in labels:
        ys = slice(max(0, sl[1].start - pad), min(ny, sl[1].stop + pad))
        xs = slice(max(0, sl[2].start - pad), min(nx, sl[2].stop + pad))
        ka, kb = max(0, sl[0].start - 2), min(n, sl[0].stop + 2)
        shp = (ys.stop - ys.start, xs.stop - xs.start)
        f = np.empty((kb - ka, S) + shp, np.float32)
        for j, kk in enumerate(range(ka, kb)):
            m = seen[kk, ys, xs] == g
            d = _sd(m) if m.any() else None
            for si, (c, s) in enumerate(SETTINGS):
                if d is None:
                    f[j, si] = c
                else:
                    e = np.clip(d, -c, c).astype(np.float32)
                    f[j, si] = ndimage.gaussian_filter(e, s) if s > 0 else e
        L = kb - ka
        if L < 2:
            continue
        i = np.arange(L - 1)
        idx = np.stack([np.maximum(i - 1, 0), i, i + 1, np.minimum(i + 2, L - 1)], 1)
        raw = f[idx]                                   # (L-1, 4, S, h, w)
        raw = np.moveaxis(raw, (1, 2), (-1, -2))       # (L-1, h, w, S, 4)
        r = raw[..., RANK, :]
        v = (0.5 + a) * (r[..., 1] + r[..., 2]) - a * (r[..., 0] + r[..., 3])
        z = slice(ka, kb - 1)
        cv = np.concatenate([bv[z, ys, xs], v[..., None]], -1)
        cl = np.concatenate([bl[z, ys, xs], np.full(v.shape + (1,), g, np.int32)], -1)
        cr = np.concatenate([br[z, ys, xs], raw[..., None, :, :]], -3)
        o = np.argsort(cv, -1, kind="stable")[..., :k]
        bv[z, ys, xs] = np.take_along_axis(cv, o, -1)
        bl[z, ys, xs] = np.take_along_axis(cl, o, -1)
        br[z, ys, xs] = np.take_along_axis(cr, o[..., None, None], -3)
    bl[~np.isfinite(bv)] = -1
    return bl, br


def features(raw, conf=None, kind="mr4"):
    """raw (..., k, S, 4) -> (..., k, F). Symmetric under z flip.
    conf: (..., 2) fit confidence at seen layers i and i+1 (or None)."""
    d0, d1, d2, d3 = (raw[..., j] for j in range(4))   # (..., k, S)
    if kind == "mr4":
        ss = [0]
    else:
        ss = list(range(raw.shape[-2]))
    out = []
    for s in ss:
        out += [d1[..., s] + d2[..., s], d0[..., s] + d3[..., s]]
        if kind != "mr4":
            out += [np.abs(d1[..., s] - d2[..., s])]
    if conf is not None:
        c = np.clip(conf, 0, 1)[..., None, :]          # (..., 1, 2)
        out += [c[..., 0] * d1[..., 0] + c[..., 1] * d2[..., 0],
                (c[..., 0] - c[..., 1]) * (d1[..., 0] - d2[..., 0])]
    F = np.stack(out, -1)
    if kind == "quad":
        n = F.shape[-1]
        iu = np.triu_indices(n)
        F = np.concatenate([F, (F[..., :, None] * F[..., None, :])[..., iu[0], iu[1]]], -1)
    return F.astype(np.float32)


def fit(F, valid, y, l2=1e-3, w0=None):
    """F (N, k, P), valid (N, k), y (N,) index of the true slot. Linear softmax."""
    N, k, P = F.shape
    mu = F[valid].mean(0); sd = F[valid].std(0) + 1e-6
    X = (F - mu) / sd
    X[~valid] = 0

    def f(w):
        s = X @ w
        s = np.where(valid, s, -1e9)
        s = s - s.max(1, keepdims=True)
        e = np.exp(s); Z = e.sum(1)
        p = e / Z[:, None]
        ll = s[np.arange(N), y] - np.log(Z)
        g = np.einsum("nk,nkp->p", p, X) - X[np.arange(N), y].sum(0)
        return -ll.sum() / N + l2 * w @ w, g / N + 2 * l2 * w

    w0 = np.zeros(P) if w0 is None else w0
    r = optimize.minimize(f, w0, jac=True, method="L-BFGS-B", options=dict(maxiter=500))
    return dict(w=r.x, mu=mu, sd=sd, loss=r.fun)


def predict(model, F, lab):
    X = (F - model["mu"]) / model["sd"]
    s = X @ model["w"]
    s = np.where(lab >= 0, s, -np.inf)
    j = s.argmax(-1)
    return np.take_along_axis(lab, j[..., None], -1)[..., 0]
