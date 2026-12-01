"""M1 fit: class mobilities from estimated face velocity and curvature.

Model (ANALYSIS.md 3.1-3.5, PLAN M1). Per row r (a face interval, a patch interval or a
survival row) with class c (from the grain misorientations):

- latent curvature kappa*_r ~ N(mu_c, S_c^2) (structural errors-in-variables);
- curvature measurements: x1 = kappa* + u1 (D3, the reference, loading 1),
  optionally x2 = lam kappa* + u2 (the mesh companion), u1 ~ N(0, tau1^2 g_r), u2 ~ N(0, tau2^2);
- velocity: y = m_c kappa* + e, e ~ N(0, sigma_c^2) (measurement noise and property scatter)
  for the class mode, or, with probability pi, the broad background component
  y ~ N(0, V_b) independent of kappa* (outliers, faces that do not follow the law).

Integrating kappa* out gives a Gaussian in (x1[, x2], y) per component; the log likelihood
sum_r w_r log((1 - pi) N_mode + pi N_back) is maximised directly (L-BFGS), which is the EM
fixed point. Errors-in-variables variants (`eiv`):

- `factor`: tau1, tau2 and lam free, identified by the two curvature indicators and y
  (a one-factor model; needs the companion x2 on enough rows). No groundtruth enters.
- `fixed`: tau1 given (for example the S1 error model), x2 not used.
- `none`: tau1 = 0, the plain regression of y on x1 (biased low under curvature noise).

Units: x in 1/um, y in um/min, so m is M gamma in um^2/min.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize

XS = 100.0      # internal scaling of x and y (both near 0.01 in these units)
LOG2PI = np.log(2 * np.pi)


@dataclass
class FitResult:
    m: np.ndarray            # (C,) M gamma per class, um^2/min
    mu: np.ndarray
    S: np.ndarray
    sigma: np.ndarray
    tau1: float
    tau2: float
    lam: float
    pi: float
    Vb: float
    loglik: float
    resp: np.ndarray         # background responsibility per row
    ok: bool
    n_rows: np.ndarray       # rows per class (unweighted)


def _gauss_ll(r: np.ndarray, C: np.ndarray) -> np.ndarray:
    """log N(r; 0, C) for stacked residuals r (N, d) and covariances C (N, d, d)."""
    d = r.shape[1]
    L = np.linalg.cholesky(C)
    z = np.linalg.solve(L, r[..., None])[..., 0]
    return -0.5 * (z ** 2).sum(1) - np.log(np.diagonal(L, axis1=1, axis2=2)).sum(1) \
        - 0.5 * d * LOG2PI


def _unpack(theta, C, eiv, outlier):
    p = 0
    m = theta[p:p + C]; p += C
    mu = theta[p:p + C]; p += C
    S = np.exp(theta[p:p + C]); p += C
    sig = np.exp(theta[p:p + C]); p += C
    tau1 = tau2 = lam = None
    if eiv == "factor":
        tau1, tau2, lam = np.exp(theta[p]), np.exp(theta[p + 1]), theta[p + 2]
        p += 3
    pi = Vb = None
    if outlier:
        pi = 1 / (1 + np.exp(-theta[p])); Vb = np.exp(theta[p + 1]); p += 2
    return m, mu, S, sig, tau1, tau2, lam, pi, Vb


def _row_ll(theta, X1, X2, Y, cls, g, C, eiv, outlier, tau_fixed):
    """Per-row log likelihood of the mode and of the background component."""
    m, mu, S, sig, tau1, tau2, lam, pi, Vb = _unpack(theta, C, eiv, outlier)
    if eiv != "factor":
        tau1, tau2, lam = (tau_fixed if eiv == "fixed" else 0.0), 1.0, 1.0
    N = len(Y)
    mc, muc, S2, s2 = m[cls], mu[cls], S[cls] ** 2, sig[cls] ** 2
    t1 = tau1 ** 2 * g + 1e-12
    use2 = np.isfinite(X2) if eiv == "factor" else np.zeros(N, bool)
    llm = np.empty(N)
    llb = np.empty(N)
    for has2 in (False, True):
        s = use2 if has2 else ~use2
        if not s.any():
            continue
        load = [np.ones(s.sum())] + ([np.full(s.sum(), lam)] if has2 else [])
        xs = [X1[s] - muc[s]] + ([X2[s] - lam * muc[s]] if has2 else [])
        ne = [t1[s]] + ([np.full(s.sum(), tau2 ** 2)] if has2 else [])
        d = len(load)
        # mode: (x..., y)
        a = np.stack(load + [mc[s]], 1)                       # loadings (n, d+1)
        Cm = S2[s, None, None] * a[:, :, None] * a[:, None, :]
        diag = np.stack(ne + [s2[s]], 1)
        Cm[:, np.arange(d + 1), np.arange(d + 1)] += diag
        r = np.stack(xs + [Y[s] - mc[s] * muc[s]], 1)
        llm[s] = _gauss_ll(r, Cm)
        if outlier:
            ax = np.stack(load, 1)
            Cx = S2[s, None, None] * ax[:, :, None] * ax[:, None, :]
            Cx[:, np.arange(d), np.arange(d)] += np.stack(ne, 1)
            llb[s] = _gauss_ll(np.stack(xs, 1), Cx) - 0.5 * (Y[s] ** 2 / Vb + np.log(Vb)
                                                            + LOG2PI)
    return llm, llb, pi


def fit(x1, y, cls, *, x2=None, w=None, g=None, n_cls: int = 3, eiv: str = "factor",
        tau1: float | None = None, outlier: bool = True, init: FitResult | None = None,
        pi0: float = 0.05) -> FitResult:
    """Maximum-likelihood mixture fit (see module docstring). x1, x2 in 1/um (NaN = missing
    x2), y in um/min, cls in 0..n_cls-1, w row weights (bootstrap), g per-row multiplier of
    tau1^2 (1 by default). Rows with non-finite x1 or y are dropped."""
    x1 = np.asarray(x1, float); y = np.asarray(y, float); cls = np.asarray(cls, int)
    x2 = np.full(len(x1), np.nan) if x2 is None else np.asarray(x2, float)
    w = np.ones(len(x1)) if w is None else np.asarray(w, float)
    g = np.ones(len(x1)) if g is None else np.asarray(g, float)
    keep = np.isfinite(x1) & np.isfinite(y) & (w > 0)
    X1, X2, Y, K, W, G = x1[keep] * XS, x2[keep] * XS, y[keep] * XS, cls[keep], w[keep], g[keep]
    C = n_cls
    tf = None if tau1 is None else tau1 * XS
    if init is not None and init.ok:
        th = [init.m, init.mu * XS, np.log(init.S * XS), np.log(init.sigma * XS)]
        if eiv == "factor":
            th.append([np.log(init.tau1 * XS), np.log(init.tau2 * XS), init.lam])
        if outlier:
            th.append([np.log(max(init.pi, 1e-3) / (1 - max(init.pi, 1e-3))),
                       np.log(init.Vb * XS ** 2)])
        theta0 = np.concatenate([np.atleast_1d(t) for t in th])
    else:
        m0, mu0, S0, s0 = [], [], [], []
        for c in range(C):
            s = K == c
            if s.sum() < 3:
                m0.append(1.0); mu0.append(0.0); S0.append(1.0); s0.append(1.0)
                continue
            xx, yy, ww = X1[s], Y[s], W[s]
            mm = np.sum(ww * xx * yy) / np.sum(ww * xx * xx)
            m0.append(mm * 1.3)
            mu0.append(np.average(xx, weights=ww))
            S0.append(np.sqrt(max(np.average((xx - mu0[-1]) ** 2, weights=ww) / 2, 1e-4)))
            s0.append(np.sqrt(max(np.average((yy - mm * xx) ** 2, weights=ww), 1e-6)))
        th = [m0, mu0, np.log(S0), np.log(s0)]
        if eiv == "factor":
            th.append([np.log(np.median(S0)), np.log(np.median(S0)), 1.0])
        if outlier:
            th.append([np.log(pi0 / (1 - pi0)), np.log(25 * np.average(Y ** 2, weights=W))])
        theta0 = np.concatenate([np.atleast_1d(np.asarray(t, float)) for t in th])

    def nll(theta):
        try:
            llm, llb, pi = _row_ll(theta, X1, X2, Y, K, G, C, eiv, outlier, tf)
        except np.linalg.LinAlgError:
            return 1e30
        if outlier:
            ll = np.logaddexp(np.log1p(-pi) + llm, np.log(pi) + llb)
        else:
            ll = llm
        v = -np.sum(W * ll)
        return v if np.isfinite(v) else 1e30

    bounds = [(None, None)] * len(theta0)
    nC = 4 * C
    for q in range(2 * C, nC):
        bounds[q] = (-12, 6)
    if eiv == "factor":
        bounds[nC] = bounds[nC + 1] = (-12, 6)
        bounds[nC + 2] = (0.05, 20)
    if outlier:
        bounds[-2] = (np.log(1e-4 / (1 - 1e-4)), np.log(0.5 / 0.5))
        bounds[-1] = (-12, 20)
    r = minimize(nll, theta0, method="L-BFGS-B", bounds=bounds,
                 options=dict(maxiter=3000, maxfun=20000))
    th = r.x
    m, mu, S, sig, t1, t2, lam, pi, Vb = _unpack(th, C, eiv, outlier)
    llm, llb, pi_ = _row_ll(th, X1, X2, Y, K, G, C, eiv, outlier, tf)
    resp = np.zeros(len(x1))
    if outlier:
        a = np.log(pi_) + llb
        b = np.log1p(-pi_) + llm
        resp_k = np.exp(a - np.logaddexp(a, b))
        resp[keep] = resp_k
    if eiv == "factor":
        tau1v, tau2v, lamv = t1 / XS, t2 / XS, float(lam)
    else:
        tau1v, tau2v, lamv = (tau1 or 0.0), np.nan, np.nan
    return FitResult(m=np.asarray(m), mu=np.asarray(mu) / XS, S=S / XS, sigma=sig / XS,
                     tau1=float(tau1v), tau2=float(tau2v), lam=lamv,
                     pi=float(pi) if outlier else 0.0, Vb=float(Vb) / XS ** 2 if outlier else
                     np.nan, loglik=float(-r.fun), resp=resp, ok=bool(r.success),
                     n_rows=np.bincount(K, minlength=C))


def ols_origin(x, y, cls, w=None, n_cls: int = 3) -> np.ndarray:
    """Weighted least squares of y on x through the origin, per class."""
    x, y, cls = np.asarray(x, float), np.asarray(y, float), np.asarray(cls, int)
    w = np.ones(len(x)) if w is None else np.asarray(w, float)
    ok = np.isfinite(x) & np.isfinite(y)
    out = np.full(n_cls, np.nan)
    for c in range(n_cls):
        s = ok & (cls == c)
        if s.sum() >= 2:
            out[c] = np.sum(w[s] * x[s] * y[s]) / np.sum(w[s] * x[s] ** 2)
    return out


def grain_weights(pairs: np.ndarray, rng: np.random.Generator, grains=None) -> np.ndarray:
    """Bootstrap over grains: draw grains with replacement; a row (face of grains i, j) gets
    weight (n_i + n_j) / 2, n the number of times its grains were drawn."""
    pairs = np.asarray(pairs)
    grains = np.unique(pairs) if grains is None else np.asarray(grains)
    cnt = np.bincount(rng.integers(0, len(grains), len(grains)), minlength=len(grains))
    pos = np.searchsorted(grains, pairs)
    return 0.5 * (cnt[pos[:, 0]] + cnt[pos[:, 1]])
