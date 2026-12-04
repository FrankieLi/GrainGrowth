"""E0b: null pair with a class-stratified curvature map (PLAN E0b, D-20261130-N164).

Pure helpers on arrays; the measurement is E0's (`ggm.motion.e0`), unchanged.

**Class-stratified map.** For a size bin b and face class c (twin, low angle, general, from
measured misorientation), M_k(c, b) = Q_full(c, b) / Q_null(c, b) on the map realization (A),
with Q robust variances of the standardised errors as in E0. A cell with fewer than `min_rows`
rows on the map side takes the pooled M_k(b) of its bin (`class_map`).

**Mixture prediction.** On a target (A2 or real data), with face shares w_c of the bin
(geometry: counts of faces per class, not a mobility class ratio), the predicted
full-resolution standardised error variance is sum_c w_c M_k(c, b) Q_null,target(c, b); a
target cell with fewer than `min_rows` rows takes the target's pooled Q_null(b) (and, on
simulation, its pooled Q_full(b)) (`mixture`). On simulation it is compared with the observed
mixture sum_c w_c Q_full,target(c, b) built the same way, so both sides average the same cells.

**Tails.** Rates beyond k robust sd with the median and MAD taken per size bin, then pooled
(`binned_tail_rates`), so bins of different spread do not inflate the pooled tail.
"""
from __future__ import annotations

import numpy as np

from .e0 import MAD_K


def class_map(Qf: dict, Qn: dict, n: dict, M_pooled: float, min_rows: int) -> dict:
    """{class: (M, stratified?)}; classes with n < min_rows (or no finite M) take M_pooled."""
    out = {}
    for c in n:
        m = Qf[c] / Qn[c] if (n[c] >= min_rows and Qn[c] and np.isfinite(Qf[c])
                               and np.isfinite(Qn[c])) else np.nan
        out[c] = (float(m), True) if np.isfinite(m) else (float(M_pooled), False)
    return out


def mixture(n_t: dict, M: dict, Qn_t: dict, Qn_pool: float, min_rows: int,
            Qf_t: dict | None = None, Qf_pool: float | None = None) -> dict:
    """Mixture over classes with target face shares w_c = n_t[c] / sum n_t.

    M: {class: M_k} (already with the map-side fallback). Returns pred = sum w M Qn and, when
    Qf_t is given, obs = sum w Qf, ratio = sqrt(pred / obs) (predicted over observed sd)."""
    tot = float(sum(n_t.values()))
    pred = obs = 0.0
    w = {}
    for c, nc in n_t.items():
        if nc == 0:
            continue
        w[c] = nc / tot
        small = nc < min_rows
        qn = Qn_pool if small or not np.isfinite(Qn_t[c]) else Qn_t[c]
        pred += w[c] * M[c] * qn
        if Qf_t is not None:
            qf = Qf_pool if small or not np.isfinite(Qf_t[c]) else Qf_t[c]
            obs += w[c] * qf
    out = dict(pred=float(pred), shares=w)
    if Qf_t is not None:
        out["obs"] = float(obs)
        out["ratio"] = float(np.sqrt(pred / obs)) if obs > 0 else np.nan
    return out


def judge(point: float, upper: float | None, lo: float, hi: float, ub: float) -> bool:
    """Point estimate inside [lo, hi] and the 95% upper bound (97.5th percentile of the
    bootstrap) below ub."""
    return bool(np.isfinite(point) and lo <= point <= hi and upper is not None
                and np.isfinite(upper) and upper < ub)


def binned_tail_rates(x, bins, ks=(3.0, 4.0, 6.0), min_rows: int = 3) -> dict:
    """Pooled fraction of rows with |x - median_b| / (1.4826 MAD_b) > k, median and MAD per
    bin b (bins with fewer than min_rows finite rows are left out). Also per-bin rates."""
    x = np.asarray(x, float)
    bins = np.asarray(bins)
    z = np.full(len(x), np.nan)
    for b in np.unique(bins):
        s = (bins == b) & np.isfinite(x)
        if s.sum() < min_rows:
            continue
        med = np.median(x[s])
        sd = MAD_K * np.median(np.abs(x[s] - med))
        z[s] = np.abs(x[s] - med) / max(sd, 1e-300)
    ok = np.isfinite(z)
    out = {f"gt{k:g}": float(np.mean(z[ok] > k)) if ok.any() else np.nan for k in ks}
    out["rows"] = int(ok.sum())
    return out


def outlier_rule(r_real: float, r_A: float, r_A2: float, factor: float) -> dict:
    """Recalibrated e4 rule: the reference is the larger of the two simulation null tail rates
    (beyond 4 robust sd, per-bin standardised); keep the frozen broad background only if the
    real rate is at most `factor` times it, else add the pre-fit null-displacement flag."""
    ref = max(r_A, r_A2)
    keep = bool(np.isfinite(r_real) and r_real <= factor * ref)
    return dict(reference=float(ref), threshold=float(factor * ref), rate_real=float(r_real),
                keep_background_only=keep)


def twin_systematic(M_A: float, M_A2: float, ratio_draws) -> float:
    """Relative systematic u of the twin map: the envelope of |r - 1| over the point ratio
    r = M_twin(A2) / M_twin(A) and its 95% bootstrap interval (independent draws)."""
    r = np.asarray(ratio_draws, float)
    r = r[np.isfinite(r)]
    pts = [M_A2 / M_A] + ([np.percentile(r, 2.5), np.percentile(r, 97.5)] if len(r) else [])
    return float(max(abs(p - 1.0) for p in pts))


def classes_of_pairs(pairs, quat_of_id: dict, classify) -> np.ndarray:
    """Class index per (i, j) from measured orientations (`classify(q1, q2)`, e.g.
    PropertyModel.classify); -1 where a grain has no orientation."""
    pairs = np.asarray(pairs, int).reshape(-1, 2)
    have = np.array([(int(a) in quat_of_id) and (int(b) in quat_of_id) for a, b in pairs],
                    bool)
    out = np.full(len(pairs), -1, np.int64)
    if have.any():
        q1 = np.array([quat_of_id[int(a)] for a, _ in pairs[have]])
        q2 = np.array([quat_of_id[int(b)] for _, b in pairs[have]])
        out[have] = classify(q1, q2)
    return out
