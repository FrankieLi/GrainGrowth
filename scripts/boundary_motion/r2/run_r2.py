"""R2 trade-off sweep, part 1: static spheres (smoothing scale s x h x R x label noise x
anisotropy). Settles hypothesis H "two optimal scales" (PLAN.md R2).

    uv run --group dev python -W ignore scripts/boundary_motion/r2/run_r2.py --out runs/r2

Design (D-20261130-N72): one sphere (grain 1 in grain 2), radius R in RADII um, box
2 R + 24 um rounded up to 8 um, centre at a random sub-voxel offset per seed (4 seeds);
measured at cubic h = 2, 2.83, 4 um and anisotropic (dz, dy, dx) = (4, 2.3, 2.3) um, with
label noise p = 0 everywhere and p = 0.1, 0.3 at h = 2 and 4 um. Meshed with
`recon_r2.mesh_r2` (centroid seeding), every face split and smoothed (`lap`, `taubin`) over
the s grid `recon_r2.S_OVER_H`; arm `jet` fits the raw mesh within r = 2 s.

Per vertex: position error = |x - c| - R (um, positive outward); curvature error relative,
(kappa - kappa_true) / |kappa_true|, at up to 2000 vertices by the jet fit within 2 h on the
smoothed mesh. Errors are summed per group (seed, octant of the vertex direction in a fixed
rotated frame, |n_z| tercile), written to runs/r2/static_groups.csv.gz; the analysis
bootstraps over (seed, octant).

Writes in --results: r2_static_curves.csv, r2_sstar.csv, r2_exponents.csv,
r2_twoscales.csv, r2_aniso.csv, r2_noise.csv, r2_pareto.csv, r2_static.png and the static part
of r2_gate.json. `--reanalyse` redoes them from the group file. No wall-clock times.
"""
from __future__ import annotations

import argparse
import csv
import gzip
import json
import os
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from ggm.motion import recon_r2 as Q
from ggm.motion.analytic import sphere_state
from ggm.motion.vexp import VirtualExperiment

UM = 1e-3
REPO = Path(__file__).resolve().parents[3]
RADII = (10, 14, 20, 28, 40, 56, 80)
HKEYS = {"c2": (2.0, 2.0, 2.0), "c2.83": (2.83, 2.83, 2.83), "c4": (4.0, 4.0, 4.0),
         "a4": (4.0, 2.3, 2.3)}
NOISE = {"c2": (0.0, 0.1, 0.3), "c4": (0.0, 0.1, 0.3), "c2.83": (0.0,), "a4": (0.0,)}
JET_S = tuple(s for s in Q.S_OVER_H if 0 < s <= 4.0)
NZ_EDGES = (0.0, 1 / 3, 2 / 3, 1.0001)
ROT = Rotation.from_rotvec([0.31, -0.52, 0.17]).as_matrix()
PRED = {"position": (2 / 3, -1 / 3), "curvature": (2 / 5, -3 / 5)}   # (h, kappa) exponents
N_CURV = 2000


def hval(hkey):
    return float(max(HKEYS[hkey]))


# ---------------------------------------------------------------------- one run
def static_task(args):
    Rum, hkey, noise, seed = args
    sp = np.array(HKEYS[hkey]) * UM
    h = float(sp.max())
    rng = np.random.default_rng([int(Rum), int(hval(hkey) * 100), int(noise * 100), seed])
    L = 8 * np.ceil((2 * Rum + 24) / 8)
    c = np.full(3, L / 2) * UM + rng.uniform(0, 1, 3) * sp
    dom = {"lo": [0.0, 0.0, 0.0], "hi": [L * UM] * 3}
    st = sphere_state("s", c, Rum * UM, 0.0, domain=dom)
    kt = float(st.faces.curvature[0])                        # -2 / R (face (1, 2))
    vol = VirtualExperiment.covering(dom["lo"], dom["hi"], sp, label_noise=noise,
                                     seed=1000 * seed + 7).run(st)
    S = Q.mesh_r2(vol)
    P = Q.split_faces(S)
    keep = np.all(P.mesh.pair == [1, 2], axis=1)
    fv = np.unique(P.mesh.triangles[keep])
    u = (P.mesh.vertices - c) / np.linalg.norm(P.mesh.vertices - c, axis=1, keepdims=True)
    ur = u @ ROT.T
    octant = (ur[:, 0] > 0) * 4 + (ur[:, 1] > 0) * 2 + (ur[:, 2] > 0)
    nzb = np.digitize(np.abs(u[:, 0]), NZ_EDGES) - 1
    grp = octant * 3 + nzb
    cidx = fv if len(fv) <= N_CURV else np.sort(rng.choice(fv, N_CURV, replace=False))
    e_len = np.linalg.norm(np.diff(S.vertices[S.triangles[S.pair[:, 0] > 0]][:, [0, 1, 2, 0]],
                                   axis=1), axis=2).mean() / UM
    rows = []

    def add(arm, s_h, qty, err, g, face_err=np.nan):
        ok = np.isfinite(err)
        for gg in np.unique(g):
            m = ok & (g == gg)
            rows.append((Rum, hkey, noise, seed, arm, s_h, qty, int(gg // 3), int(gg % 3),
                         int(m.sum()), float(err[m].sum()), float((err[m] ** 2).sum()),
                         face_err))

    vareas = None
    for arm in Q.SMOOTH_ARMS:
        for s_h, M in Q.smooth(P, Q.S_OVER_H, arm=arm):
            d = (np.linalg.norm(M.vertices[fv] - c, axis=1) - Rum * UM) / UM
            add(arm, s_h, "position", d, grp[fv])
            k = Q.vertex_curvature(M, P.face_of_vertex, 2 * h, cidx)
            vareas = Q.vertex_areas(M)[cidx]
            ok = np.isfinite(k)
            fe = (np.average(k[ok], weights=vareas[ok]) - kt) / abs(kt) if ok.any() else np.nan
            add(arm, s_h, "curvature", (k - kt) / abs(kt), grp[cidx], fe)
    for s_h in JET_S:
        k = Q.vertex_curvature(P.mesh, P.face_of_vertex, 2 * s_h * h, cidx)
        a = Q.vertex_areas(P.mesh)[cidx]
        ok = np.isfinite(k)
        fe = (np.average(k[ok], weights=a[ok]) - kt) / abs(kt) if ok.any() else np.nan
        add("jet", s_h, "curvature", (k - kt) / abs(kt), grp[cidx], fe)
    meta = (Rum, hkey, noise, seed, int(len(fv)), round(float(e_len), 4),
            int(S.stats["n_grains"]))
    return rows, meta


# ---------------------------------------------------------------------- analysis
GCOLS = ("R_um", "hkey", "noise", "seed", "arm", "s_over_h", "qty", "octant", "nzbin", "n",
         "sum", "sumsq", "face_err")


def read_groups(path):
    with gzip.open(path, "rt") as fh:
        rd = csv.reader(fh)
        head = next(rd)
        body = list(rd)
    T = {}
    for k, n in enumerate(head):
        col = [r[k] for r in body]
        try:
            T[n] = np.array([float(x) if x != "" else np.nan for x in col])
        except ValueError:
            T[n] = np.array(col)
    return T


def cell_keys(T):
    return sorted({(float(r), str(hk), float(nz), str(a), str(q)) for r, hk, nz, a, q in
                   zip(T["R_um"], T["hkey"], T["noise"], T["arm"], T["qty"])})


class Cell:
    """Group sums of one (R, h, noise, arm, qty): arrays [s, group] of n, sum, sumsq; groups
    are (seed, octant); face_err per (s, seed)."""

    def __init__(self, T, m, nzsel=None):
        s_vals = np.unique(T["s_over_h"][m])
        seeds = np.unique(T["seed"][m]).astype(int)
        self.s = s_vals
        self.seeds = seeds
        G = len(seeds) * 8
        self.n = np.zeros((len(s_vals), G))
        self.sum = np.zeros_like(self.n)
        self.sq = np.zeros_like(self.n)
        self.face = np.full((len(s_vals), len(seeds)), np.nan)
        si = np.searchsorted(s_vals, T["s_over_h"][m])
        di = np.searchsorted(seeds, T["seed"][m].astype(int))
        gi = di * 8 + T["octant"][m].astype(int)
        sel = np.ones(int(m.sum()), bool) if nzsel is None else (T["nzbin"][m] == nzsel)
        np.add.at(self.n, (si[sel], gi[sel]), T["n"][m][sel])
        np.add.at(self.sum, (si[sel], gi[sel]), T["sum"][m][sel])
        np.add.at(self.sq, (si[sel], gi[sel]), T["sumsq"][m][sel])
        self.face[si, di] = T["face_err"][m]

    def curve(self, w=None):
        w = np.ones(self.n.shape[1]) if w is None else w
        n = self.n @ w
        with np.errstate(invalid="ignore", divide="ignore"):
            return np.sqrt((self.sq @ w) / n), (self.sum @ w) / n

    def boot_weights(self, B, rng):
        G = self.n.shape[1]
        return np.stack([np.bincount(rng.integers(0, G, G), minlength=G) for _ in range(B)])


def argmin_log(s, y):
    """Minimum of y(s) over s > 0 by a parabola in log s through the lowest point and its
    neighbours; returns (s*, y_min, boundary flag)."""
    ok = (s > 0) & np.isfinite(y)
    s, y = s[ok], y[ok]
    if len(s) < 3:
        return np.nan, np.nan, True
    k = int(np.argmin(y))
    if k == 0 or k == len(s) - 1:
        return float(s[k]), float(y[k]), True
    x = np.log(s[k - 1:k + 2])
    a, b, c0 = np.polyfit(x, np.log(y[k - 1:k + 2]), 2)
    xm = -b / (2 * a) if a > 0 else x[1]
    xm = float(np.clip(xm, x[0], x[2]))
    return float(np.exp(xm)), float(np.exp(np.polyval([a, b, c0], xm))), False


def analyse_static(T, res, n_boot, rng_seed=0):
    rng = np.random.default_rng(rng_seed)
    curves, sstar, boots = [], [], {}
    for key in cell_keys(T):
        Rum, hk, nz, arm, qty = key
        m = ((T["R_um"] == Rum) & (T["hkey"] == hk) & (T["noise"] == nz) & (T["arm"] == arm)
             & (T["qty"] == qty))
        C = Cell(T, m)
        rms, bias = C.curve()
        fe = np.sqrt(np.nanmean(C.face ** 2, 1))
        h = hval(hk)
        for k, s_h in enumerate(C.s):
            curves.append(dict(R_um=Rum, hkey=hk, h_um=h, noise=nz, arm=arm, qty=qty,
                               s_over_h=s_h, s_um=s_h * h, n=int(C.n[k].sum()),
                               rms=rms[k], bias=bias[k], face_mean_rms=fe[k]))
        s_opt, y_opt, edge = argmin_log(C.s, rms)
        W = C.boot_weights(n_boot, rng)
        bs = np.array([argmin_log(C.s, C.curve(w)[0])[0] for w in W])
        boots[key] = bs
        lo, hi = np.nanpercentile(bs, [2.5, 97.5])
        fs, fy, fedge = argmin_log(C.s, fe) if qty == "curvature" else (np.nan, np.nan, True)
        sstar.append(dict(R_um=Rum, hkey=hk, h_um=h, R_over_h=Rum / h, noise=nz, arm=arm,
                          qty=qty, s_star_over_h=s_opt, s_star_um=s_opt * h,
                          lo_um=lo * h, hi_um=hi * h, at_grid_edge=int(edge),
                          rms_at_s_star=y_opt, rms_raw=rms[0],
                          face_mean_s_star_over_h=fs if qty == "curvature" else np.nan,
                          face_mean_rms_at_s_star=fy, face_mean_at_grid_edge=int(fedge)))
    return curves, sstar, boots


def fit_exponents(sstar, boots, n_boot):
    """log s* = a + b log h + c log |kappa| over cubic, noise-free cells with an interior
    minimum; intervals from the bootstrap replicates (cells resampled independently)."""
    out = []
    for arm in ("lap", "taubin", "jet"):
        for qty in ("position", "curvature", "curvature_eff"):
            # curvature_eff: s_eff = sqrt(s*^2 + h^2), adding the 2 h jet ball (variance
            # (2 h)^2 / 4) of the curvature read-out on the smoothed mesh (lap, taubin only)
            eff = qty == "curvature_eff"
            if eff and arm == "jet":
                continue
            q0 = "curvature" if eff else qty
            cells = [r for r in sstar if r["arm"] == arm and r["qty"] == q0
                     and r["noise"] == 0 and r["hkey"].startswith("c")]
            use = [r for r in cells if not r["at_grid_edge"]]
            if len(use) < 4:
                continue
            X = np.array([[1, np.log(r["h_um"]), np.log(2 / r["R_um"])] for r in use])
            hh = np.array([r["h_um"] for r in use])
            tr = (lambda v: np.sqrt(v ** 2 + hh[:, None] ** 2)) if eff else (lambda v: v)
            y = np.log(tr(np.array([r["s_star_um"] for r in use])[:, None])[:, 0])
            coef = np.linalg.lstsq(X, y, rcond=None)[0]
            res = y - X @ coef
            B = np.array([boots[(r["R_um"], r["hkey"], r["noise"], arm, q0)] for r in use])
            B = tr(B * hh[:, None])
            cb = []
            for k in range(n_boot):
                yy = np.log(B[:, k])
                if np.all(np.isfinite(yy)):
                    cb.append(np.linalg.lstsq(X, yy, rcond=None)[0])
            cb = np.array(cb)
            lo, hi = np.percentile(cb, [2.5, 97.5], axis=0)
            pb, pc = PRED[q0]
            out.append(dict(arm=arm, qty=qty, n_cells=len(use), n_cells_at_edge=len(cells)
                            - len(use), b_h=coef[1], b_lo=lo[1], b_hi=hi[1], c_kappa=coef[2],
                            c_lo=lo[2], c_hi=hi[2], prefactor_um=np.exp(coef[0]),
                            resid_rms_log=float(np.sqrt(np.mean(res ** 2))),
                            pred_b_h=pb, pred_c_kappa=pc,
                            pred_b_in_ci=int(lo[1] <= pb <= hi[1]),
                            pred_c_in_ci=int(lo[2] <= pc <= hi[2])))
    return out


def two_scales(sstar, T, n_boot, rng_seed=2):
    """Per noise-free cell (every spacing: cubic 2, 2.83, 4 um and anisotropic a4) and arm:
    s*_curvature / s*_position with a 95% interval, and the pooled geometric mean over the
    cells with an interior minimum for both quantities.

    The two s* of a cell come from the same meshes and (seed, octant) groups, so each bootstrap
    replicate resamples the groups once and applies the same weights to the position and the
    curvature curves (cells, being independent meshes, get independent weights). These
    replicates are drawn from their own generator, apart from the per-quantity s* intervals
    of `analyse_static`.

    s is the nominal kernel width. `recon_r2.gauss_operator` cuts the Gaussian at 2.5 s; on a
    surface that truncation leaves a per-axis standard deviation of about 0.92 s, so the
    effective smoothing scale is about 0.9 of the nominal s (for both quantities alike, so the
    ratio is unaffected)."""
    rng = np.random.default_rng(rng_seed)
    out = []
    for arm in Q.SMOOTH_ARMS:
        ratios = []
        for r in sstar:
            if r["arm"] != arm or r["qty"] != "position" or r["noise"] != 0:
                continue
            k = next((x for x in sstar if x["arm"] == arm and x["qty"] == "curvature"
                      and x["R_um"] == r["R_um"] and x["hkey"] == r["hkey"]
                      and x["noise"] == 0), None)
            if k is None:
                continue
            cells = []
            for qty in ("position", "curvature"):
                m = ((T["R_um"] == r["R_um"]) & (T["hkey"] == r["hkey"]) & (T["noise"] == 0)
                     & (T["arm"] == arm) & (T["qty"] == qty))
                cells.append(Cell(T, m))
            cx, ck = cells
            assert np.array_equal(cx.seeds, ck.seeds)
            W = cx.boot_weights(n_boot, rng)
            bx = np.array([argmin_log(cx.s, cx.curve(w)[0])[0] for w in W])
            bk = np.array([argmin_log(ck.s, ck.curve(w)[0])[0] for w in W])
            br = bk / bx
            lo, hi = np.nanpercentile(br, [2.5, 97.5])
            ratio = k["s_star_um"] / r["s_star_um"]
            edge = int(r["at_grid_edge"] or k["at_grid_edge"])
            out.append(dict(arm=arm, hkey=r["hkey"], h_um=r["h_um"], R_um=r["R_um"],
                            s_x_um=r["s_star_um"], s_k_um=k["s_star_um"], ratio=ratio,
                            lo=lo, hi=hi, at_grid_edge=edge, ratio_gt_1=int(lo > 1)))
            if not edge:
                ratios.append(np.log(br))
        if ratios:
            Rm = np.array(ratios)
            g = np.exp(np.nanmean(Rm, 0))
            out.append(dict(arm=arm, hkey="pooled", h_um=np.nan, R_um=np.nan, s_x_um=np.nan,
                            s_k_um=np.nan, ratio=float(np.exp(np.mean(
                                [np.log(r["ratio"]) for r in out if r["arm"] == arm
                                 and r["hkey"] != "pooled" and not r["at_grid_edge"]]))),
                            lo=np.nanpercentile(g, 2.5), hi=np.nanpercentile(g, 97.5),
                            at_grid_edge=0, ratio_gt_1=int(np.nanpercentile(g, 2.5) > 1)))
    return out


def aniso_table(T, sstar, n_boot, rng_seed=1):
    """Anisotropic (4, 2.3, 2.3) minus cubic 4 and cubic 2.83 um at the same physical s:
    position bias and RMS, curvature bias and RMS, per R, at s = 0 and at the cubic-4 s* of
    that (R, arm, qty); per |n_z| tercile for the position bias. Intervals: independent
    bootstraps over (seed, octant) of the two cells."""
    rng = np.random.default_rng(rng_seed)
    out = []
    for arm in Q.SMOOTH_ARMS:
        for qty in ("position", "curvature"):
            for Rum in RADII:
                ref = next(r for r in sstar if r["arm"] == arm and r["qty"] == qty
                           and r["R_um"] == Rum and r["hkey"] == "c4" and r["noise"] == 0)
                for base in ("c4", "c2.83"):
                    for nzsel in (None, 0, 1, 2):
                        if nzsel is not None and base != "c4":
                            continue
                        cells = {}
                        for hk in ("a4", base):
                            m = ((T["R_um"] == Rum) & (T["hkey"] == hk) & (T["noise"] == 0)
                                 & (T["arm"] == arm) & (T["qty"] == qty))
                            cells[hk] = Cell(T, m, nzsel)
                        for s_lab, s_um in (("raw", 0.0),
                                            ("s_star_c4", ref["s_star_um"])):
                            vals = {}
                            for hk, C in cells.items():
                                s_grid = C.s * hval(hk)
                                k = int(np.argmin(np.abs(s_grid - s_um)))
                                W = C.boot_weights(n_boot, rng)
                                r0, b0 = C.curve()
                                bb = np.array([C.curve(w)[1][k] for w in W])
                                rr = np.array([C.curve(w)[0][k] for w in W])
                                vals[hk] = (b0[k], r0[k], bb, rr, s_grid[k])
                            a, b = vals["a4"], vals[base]
                            db = a[2] - b[2]
                            dr = a[3] - b[3]
                            out.append(dict(
                                arm=arm, qty=qty, R_um=Rum, base=base,
                                nz_tercile="all" if nzsel is None else nzsel, s=s_lab,
                                s_um_aniso=a[4], s_um_base=b[4], bias_aniso=a[0],
                                bias_base=b[0], extra_bias=a[0] - b[0],
                                extra_bias_lo=np.nanpercentile(db, 2.5),
                                extra_bias_hi=np.nanpercentile(db, 97.5),
                                rms_aniso=a[1], rms_base=b[1], extra_rms=a[1] - b[1],
                                extra_rms_lo=np.nanpercentile(dr, 2.5),
                                extra_rms_hi=np.nanpercentile(dr, 97.5)))
    return out


def pareto(curves):
    """Position RMS against curvature RMS over s, per (h, R, arm); `front` marks points no
    other (arm, s) of the same (h, R) beats on both (curvature for lap/taubin from the same
    smoothed mesh; jet has no position of its own and pairs with the raw mesh position)."""
    out = []
    for hk in ("c2", "c2.83", "c4", "a4"):
        for Rum in RADII:
            pts = []
            pos_raw = None
            for arm in ("lap", "taubin"):
                P = {r["s_over_h"]: r["rms"] for r in curves if r["hkey"] == hk
                     and r["R_um"] == Rum and r["noise"] == 0 and r["arm"] == arm
                     and r["qty"] == "position"}
                K = {r["s_over_h"]: r["rms"] for r in curves if r["hkey"] == hk
                     and r["R_um"] == Rum and r["noise"] == 0 and r["arm"] == arm
                     and r["qty"] == "curvature"}
                pos_raw = P.get(0.0, pos_raw)
                pts += [(arm, s, P[s], K[s]) for s in sorted(P) if s in K]
            K = {r["s_over_h"]: r["rms"] for r in curves if r["hkey"] == hk
                 and r["R_um"] == Rum and r["noise"] == 0 and r["arm"] == "jet"}
            pts += [("jet", s, pos_raw, K[s]) for s in sorted(K)]
            for arm, s, x, y in pts:
                dom = any((x2 <= x and y2 <= y and (x2 < x or y2 < y)) for _, _, x2, y2 in pts)
                out.append(dict(hkey=hk, R_um=Rum, arm=arm, s_over_h=s, position_rms_um=x,
                                curvature_rel_rms=y, front=int(not dom)))
    return out


def noise_table(sstar):
    out = []
    for r in sstar:
        if r["hkey"] in ("c2", "c4") and r["arm"] in Q.SMOOTH_ARMS:
            z = next(x for x in sstar if x["arm"] == r["arm"] and x["qty"] == r["qty"]
                     and x["R_um"] == r["R_um"] and x["hkey"] == r["hkey"] and x["noise"] == 0)
            out.append(dict(arm=r["arm"], qty=r["qty"], hkey=r["hkey"], R_um=r["R_um"],
                            noise=r["noise"], s_star_um=r["s_star_um"], lo_um=r["lo_um"],
                            hi_um=r["hi_um"], at_grid_edge=r["at_grid_edge"],
                            s_star_ratio_to_p0=r["s_star_um"] / z["s_star_um"],
                            rms_at_s_star=r["rms_at_s_star"], rms_raw=r["rms_raw"]))
    return out


def plot_static(curves, sstar, exps, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 3, figsize=(16, 4.8))
    cols = {10: "#1b4f72", 20: "#2e86c1", 40: "#85c1e9", 80: "#d4ac0d"}
    for qty, a, ylab in (("position", ax[0], "vertex position RMS (um)"),
                         ("curvature", ax[1], "vertex kappa relative RMS")):
        for Rum, c in cols.items():
            for hk, ls in (("c4", "-"), ("c2", "--")):
                rr = [r for r in curves if r["arm"] == "lap" and r["qty"] == qty
                      and r["R_um"] == Rum and r["hkey"] == hk and r["noise"] == 0
                      and r["s_over_h"] > 0]
                a.plot([r["s_um"] for r in rr], [r["rms"] for r in rr], ls, color=c,
                       marker="o", ms=3, label=f"R {Rum} h {hval(hk):g}")
                st = next(r for r in sstar if r["arm"] == "lap" and r["qty"] == qty
                          and r["R_um"] == Rum and r["hkey"] == hk and r["noise"] == 0)
                a.plot([st["s_star_um"]], [st["rms_at_s_star"]], "k*", ms=8)
        a.set_xscale("log"); a.set_yscale("log")
        a.set_xlabel("smoothing scale s (um)"); a.set_ylabel(ylab)
        a.legend(fontsize=7, frameon=False, ncol=2)
    ax[0].set_title("(a) lap: position error vs s (star: s*_x); solid h 4, dashed h 2",
                    fontsize=9)
    ax[1].set_title("(b) lap: curvature error vs s (star: s*_kappa)", fontsize=9)
    mk = {"c2": "o", "c2.83": "s", "c4": "^"}
    for qty, col in (("position", "#c0392b"), ("curvature", "#2471a3")):
        for r in sstar:
            if r["arm"] != "lap" or r["qty"] != qty or r["noise"] != 0 or r["hkey"] == "a4":
                continue
            kap = 2 / r["R_um"]
            x = r["h_um"] ** PRED[qty][0] * kap ** PRED[qty][1]
            ax[2].errorbar([x], [r["s_star_um"]], yerr=[[r["s_star_um"] - r["lo_um"]],
                                                        [r["hi_um"] - r["s_star_um"]]],
                           fmt=mk[r["hkey"]], color=col, ms=4,
                           mfc="none" if r["at_grid_edge"] else col, lw=0.8)
        e = next((x for x in exps if x["arm"] == "lap" and x["qty"] == qty), None)
        if e:
            ax[2].plot([], [], "o", color=col,
                       label=f"{qty}: b_h {e['b_h']:.2f} [{e['b_lo']:.2f}, {e['b_hi']:.2f}], "
                             f"c_k {e['c_kappa']:.2f} [{e['c_lo']:.2f}, {e['c_hi']:.2f}]")
    ax[2].set_xscale("log"); ax[2].set_yscale("log")
    ax[2].set_xlabel("predicted scaling h^b kappa^c (um units; b, c from the error model)")
    ax[2].set_ylabel("measured s* (um), 95% interval")
    ax[2].set_title("(c) lap s* against the predicted laws (o h 2, s h 2.83, ^ h 4; open = "
                    "grid edge)", fontsize=9)
    ax[2].legend(fontsize=7, frameon=False)
    fig.tight_layout()
    fig.savefig(path, dpi=100)
    plt.close(fig)


# ---------------------------------------------------------------------- io
def _fmt(v):
    if isinstance(v, (float, np.floating)):
        return "" if not np.isfinite(v) else float(f"{v:.5g}")
    if isinstance(v, np.integer):
        return int(v)
    return v


def write_csv(path, rows):
    keys = []
    for r in rows:
        keys += [k for k in r if k not in keys]
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys, restval="", lineterminator="\n")
        w.writeheader()
        for r in rows:
            w.writerow({k: _fmt(v) for k, v in r.items()})


def update_gate(res_dir, part, obj):
    p = res_dir / "r2_gate.json"
    g = json.loads(p.read_text()) if p.exists() else {}
    g[part] = obj
    p.write_text(json.dumps(g, indent=1, sort_keys=True, default=_jdef) + "\n")


def _jdef(o):
    if isinstance(o, (np.floating, float)):
        return None if not np.isfinite(o) else float(f"{float(o):.5g}")
    if isinstance(o, np.integer):
        return int(o)
    raise TypeError(type(o))


def static_gate(sstar, exps, ts, an, meta):
    lap = {e["qty"]: e for e in exps if e["arm"] == "lap"}
    pooled = {r["arm"]: r for r in ts if r["hkey"] == "pooled"}
    verdict = None
    if "position" in lap and "curvature" in lap and "lap" in pooled:
        two = pooled["lap"]["lo"] > 1
        verdict = dict(
            two_scales=bool(two),
            pooled_ratio_lap=pooled["lap"]["ratio"],
            pooled_ratio_ci=[pooled["lap"]["lo"], pooled["lap"]["hi"]],
            position_exponents=[lap["position"]["b_h"], lap["position"]["c_kappa"]],
            position_ci=[[lap["position"]["b_lo"], lap["position"]["b_hi"]],
                         [lap["position"]["c_lo"], lap["position"]["c_hi"]]],
            curvature_exponents=[lap["curvature"]["b_h"], lap["curvature"]["c_kappa"]],
            curvature_ci=[[lap["curvature"]["b_lo"], lap["curvature"]["b_hi"]],
                          [lap["curvature"]["c_lo"], lap["curvature"]["c_hi"]]],
            predicted=PRED)
    lost = sum(1 for m in meta if m[6] < 2)
    return dict(design=dict(radii_um=list(RADII), spacings=HKEYS, noise=NOISE,
                            seeds=int(max(m[3] for m in meta) + 1),
                            s_over_h=list(Q.S_OVER_H), mesher_init="centroid"),
                runs=len(meta), runs_lost_grain=lost,
                s_star_cells=len(sstar),
                s_star_cells_at_grid_edge=sum(r["at_grid_edge"] for r in sstar),
                hypothesis_two_scales=verdict,
                aniso_rows=len(an))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="runs/r2")
    ap.add_argument("--results", default=str(REPO / "docs/boundary_motion/results"))
    ap.add_argument("--seeds", type=int, default=4)
    ap.add_argument("--jobs", type=int, default=3)
    ap.add_argument("--n-boot", type=int, default=400)
    ap.add_argument("--reanalyse", action="store_true")
    args = ap.parse_args()
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    res = Path(args.results); res.mkdir(parents=True, exist_ok=True)
    gpath, mpath = out / "static_groups.csv.gz", out / "static_meshes.csv"
    if not args.reanalyse:
        tasks = [(Rum, hk, nz, s) for hk in HKEYS for nz in NOISE[hk] for Rum in RADII
                 for s in range(args.seeds)]
        tasks.sort(key=lambda t: -(t[0] / hval(t[1])) ** 2)
        os.environ.setdefault("OMP_NUM_THREADS", "1")
        rows, meta = [], []
        t0 = time.perf_counter()
        with Pool(args.jobs) as pool:
            for k, (r, m) in enumerate(pool.imap_unordered(static_task, tasks)):
                rows += r; meta.append(m)
                if k % 20 == 0:
                    print(f"{k + 1}/{len(tasks)} {time.perf_counter() - t0:.0f} s", flush=True)
        rows.sort(key=lambda r: tuple(r[:9]))
        with gzip.open(gpath, "wt") as fh:
            fh.write(",".join(GCOLS) + "\n")
            for r in rows:
                fh.write(",".join(str(_fmt(x)) for x in r) + "\n")
        meta.sort()
        with open(mpath, "w") as fh:
            fh.write("R_um,hkey,noise,seed,n_face_vertices,mean_edge_um,n_grains\n")
            for m in meta:
                fh.write(",".join(str(x) for x in m) + "\n")
        print(f"runs done {time.perf_counter() - t0:.0f} s", flush=True)
    T = read_groups(gpath)
    meta = [tuple(r) for r in csv.reader(open(mpath))][1:]
    meta = [(float(a), b, float(c), int(d), int(e), float(f), int(g))
            for a, b, c, d, e, f, g in meta]
    curves, sstar, boots = analyse_static(T, res, args.n_boot)
    exps = fit_exponents(sstar, boots, args.n_boot)
    ts = two_scales(sstar, T, args.n_boot)
    an = aniso_table(T, sstar, 200)
    write_csv(res / "r2_static_curves.csv", curves)
    write_csv(res / "r2_sstar.csv", sstar)
    write_csv(res / "r2_exponents.csv", exps)
    write_csv(res / "r2_twoscales.csv", ts)
    write_csv(res / "r2_aniso.csv", an)
    write_csv(res / "r2_noise.csv", noise_table(sstar))
    write_csv(res / "r2_pareto.csv", pareto(curves))
    plot_static(curves, sstar, exps, res / "r2_static.png")
    update_gate(res, "static", static_gate(sstar, exps, ts, an, meta))
    print(json.dumps([e for e in exps], default=_jdef, indent=0)[:3000])


if __name__ == "__main__":
    main()
