"""M1b fit: class mixture with errors-in-variables on K curvature indicators.

Per row r (a face interval) of class c:
- latent curvature kappa*_r ~ N(mu_c, S_c^2);
- indicators x_rk = lam_k kappa*_r + u_rk, u_rk ~ N(0, tau_k^2 g_rk), any subset missing
  (NaN); g_rk is the per-row noise multiplier from the exact-bed calibration (face size);
- velocity y_r = m_c kappa*_r + e_r, e_r ~ N(0, sigma_c^2) for the class mode, or with
  probability pi the background y_r ~ N(0, V_b) independent of kappa* (outliers).
Loadings of the `fixed` indicators are held at given values (the reference set by the
exact-bed calibration: indicators are divided by their calibrated scale before the fit, so a
calibrated indicator has loading 1); the others are free and are a check of the calibration.

Integrating kappa* out gives a one-factor Gaussian per component, evaluated for all rows at
once with the Sherman-Morrison form (missing indicators drop out), and the weighted log
likelihood is maximised by L-BFGS-B. Units: x in 1/um, y in um/min, m in um^2/min.

M1c options: `z` (N,) a size covariate (log(A / A0)) for a size-dependent latent prior,
mu_r = mu_c + a_c z_r and S_r = S_c exp(b_c z_r) (the latent spread falls with face size);
`tau_fixed` (K,) holds the indicator noise at given values (for example the exact-bed noise
model) instead of fitting it.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import minimize

XS = 100.0
LOG2PI = np.log(2 * np.pi)


@dataclass
class EIVResult:
    m: np.ndarray
    mu: np.ndarray
    S: np.ndarray
    sigma: np.ndarray
    lam: np.ndarray
    tau: np.ndarray
    pi: float
    Vb: float
    loglik: float
    resp: np.ndarray
    ok: bool
    n_rows: np.ndarray
    message: str = ""
    extra: dict = field(default_factory=dict)


def _factor_ll(R, A, Dinv, S2):
    """log N(R; 0, S2 a a^T + D) per row; R, A, Dinv (N, d) with Dinv = 0 for missing."""
    q = (R * R * Dinv).sum(1)
    p = (A * R * Dinv).sum(1)
    t = (A * A * Dinv).sum(1)
    obs = Dinv > 0
    ld = -np.log(np.where(obs, Dinv, 1.0)).sum(1)
    den = 1.0 + S2 * t
    return -0.5 * (q - S2 * p * p / den) - 0.5 * (ld + np.log(den)) \
        - 0.5 * obs.sum(1) * LOG2PI


class _Model:
    def __init__(self, X, Y, cls, W, G, n_cls, fixed, lam_fixed, outlier, z=None,
                 tau_fixed=None):
        self.X, self.Y, self.cls, self.W, self.G = X, Y, cls, W, G
        self.z = z
        self.tau_fixed = tau_fixed
        self.C, self.K = n_cls, X.shape[1]
        self.fixed = np.asarray(fixed, bool)
        self.lam_fixed = np.asarray(lam_fixed, float)
        self.outlier = outlier
        self.obs = np.isfinite(X)
        self.X0 = np.where(self.obs, X, 0.0)

    def unpack(self, th):
        C, K = self.C, self.K
        p = 0
        m = th[p:p + C]; p += C
        mu = th[p:p + C]; p += C
        S = np.exp(th[p:p + C]); p += C
        sig = np.exp(th[p:p + C]); p += C
        nfree = int((~self.fixed).sum())
        lam = self.lam_fixed.copy()
        lam[~self.fixed] = th[p:p + nfree]; p += nfree
        if self.tau_fixed is None:
            tau = np.exp(th[p:p + K]); p += K
        else:
            tau = self.tau_fixed
        pi = Vb = None
        if self.outlier:
            pi = 1 / (1 + np.exp(-th[p])); Vb = np.exp(th[p + 1]); p += 2
        self._ab = (th[p:p + C], th[p + C:p + 2 * C]) if self.z is not None else None
        return m, mu, S, sig, lam, tau, pi, Vb

    def row_ll(self, th):
        m, mu, S, sig, lam, tau, pi, Vb = self.unpack(th)
        c = self.cls
        muc, Sc = mu[c], S[c]
        if self.z is not None:
            a, b = self._ab
            muc = muc + a[c] * self.z
            Sc = Sc * np.exp(b[c] * self.z)
        Dinv_x = np.where(self.obs, 1.0 / (tau[None, :] ** 2 * self.G + 1e-30), 0.0)
        Rx = self.X0 - lam[None, :] * muc[:, None]
        Ax = np.broadcast_to(lam[None, :], Rx.shape)
        S2 = Sc ** 2
        R = np.c_[Rx, self.Y - m[c] * muc]
        A = np.c_[Ax, m[c]]
        Dinv = np.c_[Dinv_x, 1.0 / sig[c] ** 2]
        llm = _factor_ll(R, A, Dinv, S2)
        llb = None
        if self.outlier:
            llb = _factor_ll(Rx, Ax, Dinv_x, S2) - 0.5 * (self.Y ** 2 / Vb + np.log(Vb) + LOG2PI)
        return llm, llb, pi

    def nll(self, th):
        llm, llb, pi = self.row_ll(th)
        ll = np.logaddexp(np.log1p(-pi) + llm, np.log(pi) + llb) if self.outlier else llm
        v = -np.sum(self.W * ll)
        return v if np.isfinite(v) else 1e30


def fit_eiv(X, y, cls, *, w=None, g=None, n_cls: int = 3, fixed=None, lam_fixed=None,
            outlier: bool = True, init: EIVResult | None = None, pi0: float = 0.05,
            maxiter: int = 4000, z=None, tau_fixed=None) -> EIVResult:
    """Fit the model above. X (N, K) indicators in 1/um (NaN missing), y (N,) in um/min, cls
    in 0..n_cls-1, w row weights, g (N, K) noise multipliers (1 by default). `fixed` (K,)
    bool: loadings held at `lam_fixed` (default 1); at least one must be fixed. Rows with
    non-finite y, no indicator or zero weight are dropped."""
    X = np.atleast_2d(np.asarray(X, float))
    if X.shape[0] != len(y):
        X = X.T
    y = np.asarray(y, float)
    cls = np.asarray(cls, int)
    N, K = X.shape
    w = np.ones(N) if w is None else np.asarray(w, float)
    g = np.ones((N, K)) if g is None else np.asarray(g, float)
    fixed = np.r_[True, np.zeros(K - 1, bool)] if fixed is None else np.asarray(fixed, bool)
    lam_fixed = np.ones(K) if lam_fixed is None else np.asarray(lam_fixed, float)
    if not fixed.any():
        raise ValueError("at least one loading must be fixed")
    keep = np.isfinite(y) & np.isfinite(X).any(1) & (w > 0)
    Xk = np.where(np.isfinite(g), X, np.nan)[keep] * XS
    zk = None if z is None else np.asarray(z, float)[keep]
    tfx = None if tau_fixed is None else np.asarray(tau_fixed, float) * XS
    M = _Model(Xk, y[keep] * XS, cls[keep], w[keep], np.nan_to_num(g[keep], nan=1.0), n_cls,
               fixed, lam_fixed, outlier, zk, tfx)
    C = n_cls
    if init is not None and init.ok:
        th = [init.m, init.mu * XS, np.log(init.S * XS), np.log(init.sigma * XS),
              init.lam[~fixed]]
        if tfx is None:
            th.append(np.log(init.tau * XS))
        if outlier:
            pp = min(max(init.pi, 1e-3), 0.49)
            th.append([np.log(pp / (1 - pp)), np.log(init.Vb * XS ** 2)])
        if zk is not None:
            ab = init.extra.get("ab", (np.zeros(C), np.zeros(C)))
            th += [ab[0] * XS, ab[1]]
        theta0 = np.concatenate([np.atleast_1d(np.asarray(t, float)) for t in th])
    else:
        xm = np.nanmean(Xk / np.where(fixed, lam_fixed, 1.0), axis=1)
        m0, mu0, S0, s0 = [], [], [], []
        for c in range(C):
            s = M.cls == c
            if s.sum() < 3:
                m0.append(1.0); mu0.append(0.0); S0.append(1.0); s0.append(1.0)
                continue
            xx, yy, ww = xm[s], M.Y[s], M.W[s]
            mm = np.sum(ww * xx * yy) / max(np.sum(ww * xx * xx), 1e-30)
            m0.append(mm * 1.3)
            mu0.append(np.average(xx, weights=ww))
            S0.append(np.sqrt(max(np.average((xx - mu0[-1]) ** 2, weights=ww) / 2, 1e-4)))
            s0.append(np.sqrt(max(np.average((yy - mm * xx) ** 2, weights=ww), 1e-6)))
        sd = np.array([np.nanstd(Xk[:, k]) if np.isfinite(Xk[:, k]).sum() > 2 else 1.0
                       for k in range(K)])
        th = [m0, mu0, np.log(S0), np.log(s0), np.ones(int((~fixed).sum()))]
        if tfx is None:
            th.append(np.log(np.maximum(sd / 2, 1e-3)))
        if outlier:
            th.append([np.log(pi0 / (1 - pi0)), np.log(25 * np.average(M.Y ** 2, weights=M.W))])
        if zk is not None:
            th += [np.zeros(C), np.zeros(C)]
        theta0 = np.concatenate([np.atleast_1d(np.asarray(t, float)) for t in th])
    nfree = int((~fixed).sum())
    bounds = [(None, None)] * (2 * C) + [(-12, 6)] * (2 * C) + [(0.05, 20)] * nfree \
        + ([(-12, 6)] * K if tfx is None else [])
    if outlier:
        bounds += [(np.log(1e-4 / (1 - 1e-4)), 0.0), (-12, 20)]
    if zk is not None:
        bounds += [(None, None)] * C + [(-3, 3)] * C
    r = minimize(M.nll, theta0, method="L-BFGS-B", bounds=bounds,
                 options=dict(maxiter=maxiter, maxfun=40 * maxiter))
    m, mu, S, sig, lam, tau, pi, Vb = M.unpack(r.x)
    llm, llb, pi_ = M.row_ll(r.x)
    resp = np.full(N, np.nan)
    if outlier:
        a = np.log(pi_) + llb
        b = np.log1p(-pi_) + llm
        resp[keep] = np.exp(a - np.logaddexp(a, b))
    ok = bool(r.success) or "REL_REDUCTION" in str(r.message)
    extra = {}
    if zk is not None:
        extra["ab"] = (M._ab[0] / XS, M._ab[1])
    return EIVResult(m=np.asarray(m), mu=mu / XS, S=S / XS, sigma=sig / XS, lam=lam,
                     tau=tau / XS, pi=float(pi) if outlier else 0.0,
                     Vb=float(Vb) / XS ** 2 if outlier else np.nan, loglik=float(-r.fun),
                     resp=resp, ok=ok, n_rows=np.bincount(M.cls, minlength=C),
                     message=str(r.message), extra=extra)


def ols_origin(x, y, cls, w=None, n_cls: int = 3) -> np.ndarray:
    x, y, cls = np.asarray(x, float), np.asarray(y, float), np.asarray(cls, int)
    w = np.ones(len(x)) if w is None else np.asarray(w, float)
    ok = np.isfinite(x) & np.isfinite(y) & np.isfinite(w)
    out = np.full(n_cls, np.nan)
    for c in range(n_cls):
        s = ok & (cls == c)
        if s.sum() >= 2:
            out[c] = np.sum(w[s] * x[s] * y[s]) / np.sum(w[s] * x[s] ** 2)
    return out
