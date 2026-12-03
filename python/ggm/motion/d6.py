"""D6: grain-level MacPherson-Srolovitz (MS) mobility, a curvature-free cross-check.

Per grain, dV/dt = -M gamma (2 pi L - pi E / 3) (kappa = k1 + k2, D-N23), with 2 pi L the
total mean curvature of the grain surface including the turning at its edges (L = 4 R for a
sphere of radius R in this convention) and E the triple-line length. This is the T2
convention (`t2.measure.ms_terms`: dV/dt = -2 pi m (L - E / 6)) and the M1b grain term
(`m1.geom.ms_integral`: curv + tl_turn - pi E / 3). D = 2 pi L - pi E / 3 is the "MS
driving" of a grain; its effective reduced mobility over an interval is

    k = -(V_k - V_{k-1}) / dt / ((D_{k-1} + D_k) / 2)      (interval / trapezoid form).

Estimators on a label volume (lengths in the volume's units):
- `mean_width_vox`: 2 pi L from the grain indicator smoothed with a Gaussian of std s
  voxels: the total mean curvature averaged over the level sets eps < B < 1 - eps (coarea),
  as `t2.measure._grain_pass`, but on binary labels with scipy's Gaussian derivative filters.
  Smoothing rounds edges and lowers L linearly in s, so L is extrapolated to s = 0 from two
  scales (T2's rule). Also the smoothed surface area (`area_tv`).
- `triple_length_vox`: E per grain from the grid edges where three labels meet, the
  tangent-projected count of `t2.measure.triple_lengths` (coarse cells of `cell` voxels).
- the mesh arm is `m1.geom.grain_integrals` (2 pi L = curv + tl_turn, E).
Exact beds (closed-form L and E): spheres, spherical caps on a plane (grain 1), standard
double bubbles (grains 1 and 2), Kelvin cells (BCC Voronoi, truncated octahedra).

Class mobilities: `composition_fit` regresses the grain rates on the MS driving split by the
area fractions of the grain's faces per class, y_i = sum_c f_ic D_i m_c, non-negative least
squares with a Huber loss (IRLS), rows divided by the grain's surface area.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import ndimage
from scipy.optimize import nnls

from .t2.measure import triple_lengths, triple_plaquettes

# --------------------------------------------------------------------------- exact beds


def _unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


@dataclass
class SphereSpec:
    """Grain 1 = ball (centre, R), grain 2 = everything else."""
    R: float
    center: tuple

    def labels(self, p):
        return np.where(((p - np.asarray(self.center)) ** 2).sum(-1) < self.R ** 2, 1, 2
                        ).astype(np.int32)

    def truth(self) -> dict:
        """{grain: (2 pi L, E, V)}."""
        return {1: (8 * np.pi * self.R, 0.0, 4 / 3 * np.pi * self.R ** 3)}


def cap_truth(R: float, d: float) -> dict:
    """Grain 1 of `m1.capbed.CapSpec` (ball of radius R below a plane at offset d): spherical
    part (int kappa dA = 4 pi (R + d)), flat disc, rim circle of radius rho with exterior
    dihedral angle arccos(d / R) (angle between the outward normals)."""
    rho = np.sqrt(R ** 2 - d ** 2)
    two_pi_L = 4 * np.pi * (R + d) + 2 * np.pi * rho * np.arccos(d / R)
    hgt = R + d                      # the ball part below the plane is a cap of height R + d
    V = np.pi * hgt ** 2 * (3 * R - hgt) / 3
    return {1: (two_pi_L, 2 * np.pi * rho, V)}


def bubble_truth(spec) -> dict:
    """Grains 1 and 2 of `m1.capbed.BubbleSpec` (120-degree junction, exterior angle pi / 3
    at the rim on both bubbles)."""
    D, x, rho, r3, s3 = spec._geom()
    tr = spec.truth()
    k13, a13 = tr[(1, 3)]
    k23, a23 = tr[(2, 3)]
    k12, a12 = tr[(1, 2)]
    rim = 2 * np.pi * rho
    # kappa of the separating cap seen from grain 1 (outward): -k12 (k12 = -2 / r3)
    L1 = -k13 * a13 - k12 * a12 + rim * np.pi / 3
    L2 = -k23 * a23 + k12 * a12 + rim * np.pi / 3
    return {1: (L1, rim, np.nan), 2: (L2, rim, np.nan)}


@dataclass
class KelvinSpec:
    """BCC Voronoi tessellation (truncated octahedra, Kelvin cells) of lattice constant A,
    rotated by `rotvec` (radians) about `origin`. Every edge is a triple line."""
    A: float
    origin: tuple
    rotvec: tuple

    def _site(self, p):
        from scipy.spatial.transform import Rotation
        q = (p - np.asarray(self.origin)) @ Rotation.from_rotvec(self.rotvec).as_matrix()
        q = q / self.A
        a = np.rint(q)
        b = np.floor(q) + 0.5
        da = ((q - a) ** 2).sum(-1)
        db = ((q - b) ** 2).sum(-1)
        use_b = db < da
        site = np.where(use_b[:, None], b - 0.5, a).astype(np.int64)
        return site, use_b

    def labels(self, p):
        site, sub = self._site(p)
        s = site + 40
        return (1 + ((sub.astype(np.int64) * 80 + s[:, 0]) * 80 + s[:, 1]) * 80 + s[:, 2]
                ).astype(np.int64)

    def truth_cell(self) -> tuple:
        """(2 pi L, E, V) of one cell: edge a = A sqrt(2) / 4; 24 square-hexagon edges
        (dihedral arccos(-1 / sqrt 3)), 12 hexagon-hexagon edges (arccos(-1 / 3))."""
        a = self.A * np.sqrt(2) / 4
        ext_sh = np.pi - np.arccos(-1 / np.sqrt(3))
        ext_hh = np.pi - np.arccos(-1 / 3)
        return (a * (24 * ext_sh + 12 * ext_hh), 36 * a, self.A ** 3 / 2)


def kelvin_A_for(R_eq: float) -> float:
    """Lattice constant whose cell (volume A^3 / 2) has equivalent-sphere radius R_eq."""
    return R_eq / (3 / (8 * np.pi)) ** (1 / 3)


# --------------------------------------------------------------------------- label helpers


def compact(lab: np.ndarray):
    """Relabel to 1..G (0 stays 0). Returns (compact labels int32, ids (G+1,), ids[0] = 0)."""
    ids, inv = np.unique(lab, return_inverse=True)
    if ids[0] != 0:
        ids = np.r_[0, ids]
        inv = inv + 1
    return inv.reshape(lab.shape).astype(np.int32), ids


def wall_grains(lab: np.ndarray) -> set:
    """Labels present on the outer voxel layer of the volume."""
    s = set()
    for ax in range(3):
        for idx in (0, -1):
            s |= set(np.unique(np.take(lab, idx, axis=ax)).tolist())
    s.discard(0)
    return s


def _axis_spans(lab: np.ndarray, G: int, periodic: bool):
    """Per grain and axis: (start, extent) of its occupied index range; on a periodic axis
    the range is the complement of the largest circular gap."""
    out = np.zeros((G + 1, 3, 2), np.int64)
    present = np.zeros(G + 1, bool)
    for ax in range(3):
        n = lab.shape[ax]
        idx = np.broadcast_to(
            np.arange(n).reshape([-1 if a == ax else 1 for a in range(3)]), lab.shape)
        pres = np.bincount(lab.ravel().astype(np.int64) * n + idx.ravel(),
                           minlength=(G + 1) * n).reshape(G + 1, n) > 0
        present |= pres.any(1)
        for g in np.flatnonzero(pres.any(1)):
            u = np.flatnonzero(pres[g])
            if periodic:
                gaps = np.diff(np.r_[u, u[0] + n])
                k = int(np.argmax(gaps))
                start = int(u[(k + 1) % len(u)])
                ext = int(n - gaps[k] + 1)
            else:
                start, ext = int(u[0]), int(u[-1] - u[0] + 1)
            out[g, ax] = (start, ext)
    return out, present


def grain_boxes(lab: np.ndarray, pad: int, periodic: bool, grains=None):
    """Yield (g, binary indicator float32 on the padded box) for each grain of a compact
    label array; periodic axes wrap, otherwise the box is padded with zeros."""
    G = int(lab.max())
    spans, present = _axis_spans(lab, G, periodic)
    todo = np.flatnonzero(present) if grains is None else [g for g in grains if present[g]]
    for g in todo:
        g = int(g)
        if g == 0:
            continue
        idx = []
        for ax in range(3):
            n = lab.shape[ax]
            st, ext = spans[g, ax]
            if periodic:
                idx.append((st - pad + np.arange(ext + 2 * pad)) % n)
            else:
                idx.append(np.arange(st, st + ext))
        sub = (lab[np.ix_(*idx)] == g).astype(np.float32)
        if not periodic:
            sub = np.pad(sub, pad)
        yield g, sub


def _width_one(sub: np.ndarray, s: float, eps_l: float):
    """(2 pi L, smoothed area) in voxel units of one binary indicator at smoothing s."""
    kw = dict(sigma=s, mode="constant", truncate=4.0)
    B = ndimage.gaussian_filter(sub, **kw)
    band = (B > eps_l) & (B < 1 - eps_l)
    o = {}
    for a in range(3):
        order = [0, 0, 0]
        order[a] = 1
        o[a] = ndimage.gaussian_filter(sub, order=order, **kw)[band].astype(float)
    H = {}
    for a in range(3):
        for b in range(a, 3):
            order = [0, 0, 0]
            order[a] += 1
            order[b] += 1
            H[(a, b)] = ndimage.gaussian_filter(sub, order=order, **kw)[band].astype(float)
    g2 = o[0] ** 2 + o[1] ** 2 + o[2] ** 2
    tr = H[(0, 0)] + H[(1, 1)] + H[(2, 2)]
    gHg = (o[0] ** 2 * H[(0, 0)] + o[1] ** 2 * H[(1, 1)] + o[2] ** 2 * H[(2, 2)]
           + 2 * (o[0] * o[1] * H[(0, 1)] + o[0] * o[2] * H[(0, 2)]
                  + o[1] * o[2] * H[(1, 2)]))
    ok = g2 > 1e-12
    width = float(-((g2[ok] * tr[ok] - gHg[ok]) / g2[ok]).sum()) / (1 - 2 * eps_l)
    area = float(np.sqrt(g2[ok]).sum()) / (1 - 2 * eps_l)
    return width, area


def mean_width_vox(lab: np.ndarray, sigmas, *, periodic: bool = False, eps_l: float = 0.01,
                   grains=None) -> dict:
    """2 pi L (voxel units) per grain of a compact label array at each smoothing in `sigmas`
    (voxels), plus the smoothed surface area at the smallest. Returns {g: dict(w={s: 2 pi L},
    area)}."""
    sigmas = sorted(set(float(s) for s in sigmas))
    pad = int(np.ceil(4 * max(sigmas))) + 2
    out = {}
    for g, sub in grain_boxes(lab, pad, periodic, grains):
        w, area = {}, None
        for s in sigmas:
            w[s], a = _width_one(sub, s, eps_l)
            if area is None:
                area = a
        out[g] = dict(w=w, area=area)
    return out


def extrapolate(w1: float, w2: float, s1: float, s2: float) -> float:
    """Linear extrapolation of a smoothing-dependent quantity to s = 0."""
    return w1 + (w1 - w2) * s1 / (s2 - s1)


def fit_width(w: dict, sel, model: str) -> float:
    """W0 of a polynomial fit of 2 pi L(s) over the smoothing scales `sel`: model "q2" is
    W0 + b s^2 (smooth bodies), "quad" W0 + a s + b s^2 (edges add a linear term)."""
    s = np.asarray(sel, float)
    y = np.array([w[float(x)] for x in sel])
    A = np.c_[np.ones(len(s)), s ** 2] if model == "q2" else np.c_[np.ones(len(s)), s, s ** 2]
    return float(np.linalg.lstsq(A, y, rcond=None)[0][0])


def L_candidates(w: dict, mL: float = np.nan) -> dict:
    """Every pre-registered 2 pi L candidate (D6 frozen config) from the per-scale widths
    w {s: 2 pi L(s)} and the mesh value."""
    return dict(lin12=extrapolate(w[1.0], w[2.0], 1.0, 2.0),
                q2=fit_width(w, (1.0, 1.25, 1.5), "q2"),
                quad=fit_width(w, (1.0, 1.25, 1.5, 2.0), "quad"),
                mesh=mL)


def E_candidates(E: dict, mE: float = np.nan) -> dict:
    return dict(c2=E[2], c3=E[3], c4=E[4], c6=E[6], mesh=mE)


def triple_length_vox(lab: np.ndarray, cell: int) -> np.ndarray:
    """E per label (voxel units) of a compact label array (index = label). Walls are wrapped
    by the underlying roll; only grains off the walls are meaningful on a non-periodic
    volume."""
    tp = triple_plaquettes(lab)
    return triple_lengths(tp, int(lab.max()), lab.shape, cell)["E"]


def grain_terms_vox(lab_raw: np.ndarray, h: float, *, sigma_pairs=(), cells=(), periodic=False,
                    eps_l: float = 0.01, grains=None, sigmas=()) -> dict:
    """Voxel-arm grain table of one label volume (any label values, 0 = no data).

    Returns dict(grain_id, V (count h^3), wall, area (smoothed, at the smallest s),
    two_pi_L {pair: values}, w {s: values}, E {cell: values}), arrays over grain_id;
    lengths scaled by h. `sigma_pairs` are (s1, s2) extrapolation pairs; `sigmas` adds
    smoothing scales (for `fit_width`)."""
    lab, ids = compact(lab_raw)
    G = len(ids) - 1
    sig = sorted({float(s) for p in sigma_pairs for s in p} | {float(s) for s in sigmas})
    sel = None
    if grains is not None:
        lut = {int(v): q for q, v in enumerate(ids)}
        sel = [lut[int(g)] for g in grains if int(g) in lut]
    mw = mean_width_vox(lab, sig, periodic=periodic, eps_l=eps_l, grains=sel)
    gs = np.array(sorted(mw), int)
    cnt = np.bincount(lab.ravel(), minlength=G + 1)
    walls = set() if periodic else wall_grains(lab)
    out = dict(grain_id=ids[gs].astype(np.int64), V=cnt[gs] * h ** 3,
               wall=np.array([g in walls for g in gs]),
               area=np.array([mw[g]["area"] for g in gs]) * h ** 2,
               w={s: np.array([mw[g]["w"][s] for g in gs]) * h for s in sig},
               two_pi_L={}, E={})
    for (s1, s2) in sigma_pairs:
        out["two_pi_L"][(s1, s2)] = extrapolate(out["w"][s1], out["w"][s2], s1, s2)
    for c in cells:
        out["E"][c] = triple_length_vox(lab, c)[gs] * h
    return out


def ms_driving(two_pi_L, E):
    """D = 2 pi L - pi E / 3."""
    return np.asarray(two_pi_L, float) - np.pi / 3 * np.asarray(E, float)


def interval_k(V0, V1, D0, D1, dt):
    """Effective M gamma over an interval, trapezoid form."""
    with np.errstate(divide="ignore", invalid="ignore"):
        return -(np.asarray(V1, float) - np.asarray(V0, float)) / dt / (
            0.5 * (np.asarray(D0, float) + np.asarray(D1, float)))


def vanish_k(V0, D0, t_life):
    """Effective M gamma of a grain that vanishes t_life after the state with (V0, D0):
    self-similar MS shrinkage (D ~ V^(1/3), V^(2/3) linear in t) gives
    t_life = 1.5 V0 / (k D0)."""
    with np.errstate(divide="ignore", invalid="ignore"):
        return 1.5 * np.asarray(V0, float) / (np.asarray(t_life, float) * np.asarray(D0, float))


# --------------------------------------------------------------------------- regression


def huber_nnls(X: np.ndarray, y: np.ndarray, *, c: float = 1.345, iters: int = 50,
               tol: float = 1e-10):
    """Non-negative least squares with a Huber loss by iteratively reweighted NNLS; scale
    from 1.4826 MAD of the residuals. Returns (coef, weights, scale)."""
    X = np.asarray(X, float)
    y = np.asarray(y, float)
    w = np.ones(len(y))
    beta, _ = nnls(X, y)
    scale = 1.0
    for _ in range(iters):
        r = y - X @ beta
        scale = 1.4826 * np.median(np.abs(r - np.median(r)))
        if not np.isfinite(scale) or scale <= 0:
            break
        u = np.abs(r) / (c * scale)
        w = np.where(u <= 1, 1.0, 1.0 / np.maximum(u, 1e-300))
        sw = np.sqrt(w)
        new, _ = nnls(X * sw[:, None], y * sw)
        if np.max(np.abs(new - beta)) <= tol * max(1.0, np.max(np.abs(beta))):
            beta = new
            break
        beta = new
    return beta, w, scale


def composition_fit(rate, D, frac, S, *, c: float = 1.345):
    """Class mobilities from grain rates: rate_i = -dV/dt, D_i the interval MS driving, frac
    (n, C) the area fractions of the grain's faces per class, S_i its surface area (row
    scale). Returns the coefficient per class."""
    X = np.asarray(frac, float) * np.asarray(D, float)[:, None] / np.asarray(S, float)[:, None]
    y = np.asarray(rate, float) / np.asarray(S, float)
    beta, _, _ = huber_nnls(X, y, c=c)
    return beta
