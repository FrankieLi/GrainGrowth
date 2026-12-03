"""M1c fit: rim de-attenuation (regression calibration) with a fixed, size-dependent noise
model, then a class mixture with a robust background.

Per row r (a face interval) of class c with indicator x_r (the scale-corrected rim identity),
known noise variance n_r (the exact-bed noise model, `row_noise_var`) and size bin b(r):
- latent prior per class and size bin by moments: mu_cb = mean x, S_cb^2 = var x - mean n
  (floored at `s2_floor` var x), weighted by the fit weights; a bin with fewer than `min_rows`
  rows of the class takes the class's pooled moments;
- de-attenuated curvature kappa_r = mu + l_r (x_r - mu), l_r = S^2 / (S^2 + n_r), with
  posterior variance v_r = l_r n_r (the conditional mean of the latent curvature given x);
- velocity y_r ~ (1 - pi) N(m_c kappa_r, sigma_c^2 + m_c^2 v_r) + pi N(0, V_b): the class mode
  carries the curvature uncertainty left after de-attenuation; the broad background takes the
  rows that do not follow the law (outliers). Weighted maximum likelihood (L-BFGS-B).
The noise model is not fitted here: it comes from the exact beds, so the de-attenuation
cannot trade noise against the latent spread (the M1b mixture-EIV overshoot, findings_m1c).
Units: x in 1/um, y in um/min, m in um^2/min.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize

XS = 100.0
LOG2PI = np.log(2 * np.pi)


@dataclass
class RCResult:
    m: np.ndarray
    sigma: np.ndarray
    pi: float
    Vb: float
    ok: bool
    kappa: np.ndarray       # de-attenuated curvature per input row (NaN where not used)
    post_var: np.ndarray
    resp: np.ndarray        # background responsibility per input row
    n_rows: np.ndarray
    message: str = ""


def rim_noise_sd(A_h2, c: float, p: float):
    """Single-state noise sd of the scale-corrected rim (1/um), sd = c (A / h^2)^-p."""
    return c * np.maximum(np.asarray(A_h2, float), 1.0) ** (-p)


def row_noise_var(sd0, sd1, rho: float):
    """Noise variance of the row value, the mean of the valid states (NaN sd = invalid
    state): one state sd^2; two states (sd0^2 + sd1^2 + 2 rho sd0 sd1) / 4, rho the error
    correlation between consecutive states (exact beds)."""
    sd0, sd1 = np.asarray(sd0, float), np.asarray(sd1, float)
    v0, v1 = np.isfinite(sd0), np.isfinite(sd1)
    two = (np.nan_to_num(sd0) ** 2 + np.nan_to_num(sd1) ** 2
           + 2 * rho * np.nan_to_num(sd0) * np.nan_to_num(sd1)) / 4
    return np.where(v0 & v1, two, np.where(v0, sd0 ** 2, np.where(v1, sd1 ** 2, np.nan)))


def deattenuate(x, nvar, cls, size, w, bins, *, n_cls: int = 3, min_rows: int = 40,
                s2_floor: float = 0.05):
    """Regression-calibrated curvature (see module docstring). Returns (kappa, post_var)."""
    x, nvar, size, w = (np.asarray(v, float) for v in (x, nvar, size, w))
    cls = np.asarray(cls, int)
    ok = np.isfinite(x) & np.isfinite(nvar) & (w > 0)
    b = np.clip(np.searchsorted(np.asarray(bins), size, side="right") - 1, 0, len(bins) - 2)
    kap = np.full(len(x), np.nan)
    pv = np.full(len(x), np.nan)

    def moments(s):
        ww = w[s]
        mu = np.average(x[s], weights=ww)
        vx = np.average((x[s] - mu) ** 2, weights=ww)
        s2 = max(vx - np.average(nvar[s], weights=ww), s2_floor * vx)
        return mu, s2

    for c in range(n_cls):
        sc = ok & (cls == c)
        if sc.sum() < 3:
            continue
        mu0, s20 = moments(sc)
        for q in range(len(bins) - 1):
            s = sc & (b == q)
            if not s.any():
                continue
            mu, s2 = moments(s) if s.sum() >= min_rows else (mu0, s20)
            lam = s2 / (s2 + nvar[s])
            kap[s] = mu + lam * (x[s] - mu)
            pv[s] = lam * nvar[s]
    return kap, pv


def fit_robust(kappa, post_var, y, cls, *, w=None, n_cls: int = 3, outlier: bool = True,
               pi0: float = 0.05, init: RCResult | None = None,
               mode_var: str = "het", vb_min: float | None = None) -> RCResult:
    """Class mixture with background on de-attenuated curvature (module docstring).
    mode_var "het": mode variance sigma_c^2 + m_c^2 v_r; "hom": sigma_c^2 only (every row of
    a class weighted alike, as the matched-row truth regression). vb_min (um/min)^2: lower
    bound of the background variance, so the background takes only gross outliers and cannot
    become a model of faces that move little (M1c diagnosis: a free background centred at zero
    absorbed slow faces and raised the general class)."""
    kappa, post_var, y = (np.asarray(v, float) for v in (kappa, post_var, y))
    cls = np.asarray(cls, int)
    N = len(y)
    w = np.ones(N) if w is None else np.asarray(w, float)
    keep = np.isfinite(kappa) & np.isfinite(post_var) & np.isfinite(y) & (w > 0) & (cls >= 0)
    K, V, Y, Cl, W = kappa[keep] * XS, post_var[keep] * XS ** 2, y[keep] * XS, cls[keep], w[keep]
    C = n_cls

    def unpack(th):
        m = th[:C]
        sig = np.exp(th[C:2 * C])
        if outlier:
            return m, sig, 1 / (1 + np.exp(-th[2 * C])), np.exp(th[2 * C + 1])
        return m, sig, 0.0, 1.0

    def parts(th):
        m, sig, pi, Vb = unpack(th)
        var = sig[Cl] ** 2 + (m[Cl] ** 2 * V if mode_var == "het" else 0.0)
        llm = -0.5 * ((Y - m[Cl] * K) ** 2 / var + np.log(var) + LOG2PI)
        llb = -0.5 * (Y ** 2 / Vb + np.log(Vb) + LOG2PI)
        return llm, llb, pi

    def nll(th):
        llm, llb, pi = parts(th)
        ll = np.logaddexp(np.log1p(-pi) + llm, np.log(pi) + llb) if outlier else llm
        v = -np.sum(W * ll)
        return v if np.isfinite(v) else 1e30

    if init is not None and init.ok:
        th0 = [init.m, np.log(init.sigma * XS)]
        if outlier:
            pp = min(max(init.pi, 1e-3), 0.49)
            th0.append([np.log(pp / (1 - pp)), np.log(init.Vb * XS ** 2)])
    else:
        m0, s0 = [], []
        for c in range(C):
            s = Cl == c
            if s.sum() < 2:
                m0.append(1.0); s0.append(1.0)
                continue
            mm = np.sum(W[s] * K[s] * Y[s]) / max(np.sum(W[s] * K[s] ** 2), 1e-30)
            m0.append(mm)
            s0.append(np.sqrt(max(np.average((Y[s] - mm * K[s]) ** 2, weights=W[s]) / 2,
                                  1e-6)))
        th0 = [m0, np.log(s0)]
        if outlier:
            th0.append([np.log(pi0 / (1 - pi0)), np.log(25 * np.average(Y ** 2, weights=W))])
    th0 = np.concatenate([np.atleast_1d(np.asarray(t, float)) for t in th0])
    bounds = [(None, None)] * C + [(-12, 6)] * C
    if outlier:
        lo = -12.0 if vb_min is None else float(np.log(vb_min * XS ** 2))
        bounds += [(np.log(1e-4 / (1 - 1e-4)), 0.0), (lo, max(20.0, lo + 1))]
        th0[-1] = min(max(th0[-1], lo), max(20.0, lo + 1))
    r = minimize(nll, th0, method="L-BFGS-B", bounds=bounds,
                 options=dict(maxiter=4000, maxfun=160000))
    m, sig, pi, Vb = unpack(r.x)
    llm, llb, pi_ = parts(r.x)
    resp = np.full(N, np.nan)
    if outlier:
        a = np.log(pi_) + llb
        bb = np.log1p(-pi_) + llm
        resp[keep] = np.exp(a - np.logaddexp(a, bb))
    ok = bool(r.success) or "REL_REDUCTION" in str(r.message)
    kk = np.full(N, np.nan)
    kk[keep] = kappa[keep]
    vv = np.full(N, np.nan)
    vv[keep] = post_var[keep]
    return RCResult(m=np.asarray(m, float), sigma=sig / XS, pi=float(pi),
                    Vb=float(Vb) / XS ** 2 if outlier else np.nan, ok=ok, kappa=kk,
                    post_var=vv, resp=resp, n_rows=np.bincount(Cl, minlength=C),
                    message=str(r.message))


def fit_rc(x, nvar, y, cls, size, *, w=None, bins, n_cls: int = 3, outlier: bool = True,
           min_rows: int = 40, s2_floor: float = 0.05, init: RCResult | None = None,
           mode_var: str = "het", vb_min: float | None = None):
    """De-attenuate, then the robust class fit. Weights enter both the prior moments and the
    likelihood (so a bootstrap draw re-estimates the prior)."""
    w = np.ones(len(y)) if w is None else np.asarray(w, float)
    kap, pv = deattenuate(x, nvar, cls, size, w, bins, n_cls=n_cls, min_rows=min_rows,
                          s2_floor=s2_floor)
    return fit_robust(kap, pv, y, cls, w=w, n_cls=n_cls, outlier=outlier, init=init,
                      mode_var=mode_var, vb_min=vb_min)


def broad_vb(y, factor: float = 3.0):
    """Background variance floor: factor x p99(|y|)^2 (a uniform in +-3 p99 has variance
    3 p99^2, the injected outliers of clause d)."""
    return factor * np.nanpercentile(np.abs(np.asarray(y, float)), 99) ** 2
