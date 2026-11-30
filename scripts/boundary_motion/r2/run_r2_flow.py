"""R2 trade-off sweep, part 2: flow beds (face displacement and face curvature over the
smoothing scale, assumption sets A3-A6, D-family references, anisotropic voxels).

Beds (regenerate first, as for R1; see findings_r1.md):
    uv run --group dev python -W ignore scripts/boundary_motion/r2/run_r2_flow.py --out runs/r2

Design (D-20261130-N72): beds sphR20, sphR80, plane_translate, cylinder_shrink, T1 sphere,
tricrystal, Voronoi, T1v driven Voronoi; the first 4 states (3 for sphR*), lags 1 to 3;
spacings cubic 4 and 2 um and anisotropic (4, 2.3, 2.3) um; 3 random sub-voxel placements
(seeds). Label noise p = 0.2 (A6) at cubic 4 um on sphR20, plane_translate and Voronoi.
Settings are selected on seed 0 and scored on seeds 1 and 2 (`split` column).

Arms. Mesh (recon_r2, centroid seeding): smoothing lap and taubin, and lap-pin (A3:
junction vertices fixed) on beds with junctions, at s/h in FLOW_S; displacement `ray` and
`sym` between the smoothed meshes, `ray` also volume-corrected (A5: grain volume changes from
voxel counts); curvature by the 2 h jet on the smoothed mesh. D1 l1local and l1face (every
spacing); D3 off r = 2 h, 3 h and D4 (ind corr 1.5 h curvature, ind norm 1 h displacement) at
cubic spacings only (both assume cubic voxels). A4 (lag analysis) is computed in the analysis
from the pair estimates.

Writes runs/r2/flow_{disp,curv}.csv.gz (every face) and in --results: r2_flow_disp.csv,
r2_flow_curv.csv, r2_flow_select.csv, r2_flow_maps.csv, r2_flow_assume.csv,
r2_flow_aniso.csv, r2_flow.png and the flow part of r2_gate.json. `--reanalyse` redoes them
from the face files. No wall-clock times.
"""
from __future__ import annotations

import argparse
import csv
import gzip
import importlib.util
import os
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from ggm.motion import direct_d3 as d3
from ggm.motion import direct_d4 as d4
from ggm.motion import recon_r2 as Q
from ggm.motion.direct_d1 import d1_direct, volume_areas
from ggm.motion.vexp import VirtualExperiment

UM = 1e-3
REPO = Path(__file__).resolve().parents[3]
_spec = importlib.util.spec_from_file_location("run_r1", REPO / "scripts/boundary_motion/r1/run_r1.py")
R1 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(R1)
_spec = importlib.util.spec_from_file_location("run_r2", REPO / "scripts/boundary_motion/r2/run_r2.py")
S2 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(S2)

BEDS = ("sphR20", "sphR80", "plane_translate", "cylinder_shrink", "t1_sphere",
        "t1_tricrystal", "t1_voronoi", "t1_voronoi_driven")
JUNCTION_BEDS = ("t1_tricrystal", "t1_voronoi", "t1_voronoi_driven")
NOISE_BEDS = ("sphR20", "plane_translate", "t1_voronoi")
HKEYS = {"c4": (4.0, 4.0, 4.0), "c2": (2.0, 2.0, 2.0), "a4": (4.0, 2.3, 2.3)}
FLOW_S = (0.0, 0.5, 1.0, 1.41, 2.0, 2.83, 4.0)
N_STATES = 4
BINS = R1.BINS
RH_BINS = R1.RH_BINS


def mesh_families(bed):
    f = [("lap", False), ("taubin", False)]
    if bed in JUNCTION_BEDS:
        f.append(("lap", True))
    return f


def fam_name(arm, pin):
    return f"mesh-{arm}{'-pin' if pin else ''}"


# ---------------------------------------------------------------------- one task
def flow_task(args):
    bed, hkey, noise, seed, states = args
    sp = np.array(HKEYS[hkey]) * UM
    h = float(sp.max())
    cubic = hkey.startswith("c")
    rng = np.random.default_rng([BEDS.index(bed), int(h * 1e4), int(noise * 100), seed,
                                 int(sp.min() * 1e4)])
    shift = tuple(rng.uniform(0, 1, 3) * sp)
    dom = states[0].domain or R1.t0.DOMAIN
    meas = [VirtualExperiment.covering(dom["lo"], dom["hi"], sp, sampling="centre",
                                       rigid_shift=shift, label_noise=noise,
                                       seed=10_000 * seed + k).run(st)
            for k, st in enumerate(states)]
    back = np.asarray(shift)
    drows, crows = [], []
    curv = {k: {} for k in range(len(states))}      # name -> (pairs, kappa)
    disp = {}                                       # (k0, k1) -> name -> (pairs, d)
    # ---- D-family references
    if cubic:
        for k, vol in enumerate(meas):
            pc = d3.point_curvature(vol.labels, vol.spacing, vol.origin, [2.0, 3.0, 4.0, 6.0])
            kap = pc.kappa("off")
            pairs, mean, _, _ = d3.face_means(pc, kap)
            for r in (2.0, 3.0):
                col = int(np.flatnonzero(np.isclose(pc.radii_vox, r))[0])
                curv[k][(f"D3-off-r{r:g}h", np.nan)] = (pairs, mean[:, col])
            o = d4.estimate_curvature(vol, 1.5, arm="ind", corrected=True)
            curv[k][("D4-indc-1.5h", np.nan)] = (o.face_pair, o.face_curvature)
    base = int(max(m.labels.max() for m in meas)) + 1
    areas = [volume_areas(m, ("l1local", "l1face"), base=base) for m in meas]
    lagpairs = [(k0, k0 + L) for L in (1, 2, 3) for k0 in range(len(states) - L)]
    vv = float(np.prod(sp))
    for k0, k1 in lagpairs:
        e = disp.setdefault((k0, k1), {})
        for a, o in d1_direct(meas[k0], meas[k1], arms=("l1local", "l1face"),
                              areas_a=areas[k0], areas_b=areas[k1]).items():
            e[(f"D1-{a}", np.nan)] = (o.face_pair, o.face_displacement)
        if cubic:
            o = d4.estimate_displacement(meas[k0], meas[k1], 1.0, arm="ind", variant="norm")
            e[("D4-ind-norm-1h", np.nan)] = (o.face_pair, o.face_displacement)
    # ---- mesh arms
    splits = [Q.split_faces(Q.mesh_r2(v)) for v in meas]
    dvol = {(k0, k1): Q.grain_volume_change(meas[k0].labels, meas[k1].labels, vv)
            for k0, k1 in lagpairs}
    # A5 uses the unsmoothed face areas: free per-face smoothing pulls a face's rim inwards
    # and shrinks its area, which would inflate d = dV / A
    raw_area = []
    for P in splits:
        a = P.mesh.areas
        raw_area.append({tuple(p): float(a[P.mesh.face_mask(*p)].sum())
                         for p in P.mesh.face_pairs().tolist()})
    for arm, pin in mesh_families(bed):
        fam = fam_name(arm, pin)
        sm = [dict(Q.smooth(P, FLOW_S, arm=arm, pin=pin)) for P in splits]
        for s_h in FLOW_S:
            for k, P in enumerate(splits):
                M = sm[k][s_h]
                o, _ = Q.curvature_output(P, M, 2 * h, name=fam,
                                          rng=np.random.default_rng(seed * 100 + k))
                curv[k][(fam, s_h)] = (o.face_pair, o.face_curvature)
            for k0, k1 in lagpairs:
                outs, _ = Q.displacement(sm[k0][s_h], sm[k1][s_h], name=fam)
                e = disp[(k0, k1)]
                for darm, o in outs.items():
                    e[(f"{fam}-{darm}", s_h)] = (o.face_pair, o.face_displacement)
                o = outs["ray"]
                area = np.array([0.5 * (raw_area[k0][tuple(p)] + raw_area[k1][tuple(p)])
                                 for p in o.face_pair.tolist()])
                d5 = Q.volume_consistent(o.face_pair, o.face_displacement, area, dvol[(k0, k1)])
                e[(f"{fam}-ray-A5", s_h)] = (o.face_pair, d5)
        del sm
    # ---- rows
    for k, st in enumerate(states):
        tidx = st.faces.index()
        for (name, s_h), (pairs, val) in curv[k].items():
            oi = {tuple(p): q for q, p in enumerate(np.asarray(pairs).tolist())}
            for (a, b), r_ in tidx.items():
                kt = st.faces.curvature[r_]
                ke = val[oi[(a, b)]] if (a, b) in oi else np.nan
                crows.append((bed, hkey, noise, name, s_h, seed, k, a, b,
                              float(st.faces.area[r_] / UM ** 2), float(kt * UM),
                              float(ke * UM), R1.face_scale_um(bed, st, kt)))
    for (k0, k1), e in disp.items():
        truth = R1.lag_truth(states, k0, k1)
        tidx = truth.faces.index()
        for (name, s_h), (pairs, val) in e.items():
            oi = {tuple(p): q for q, p in enumerate(np.asarray(pairs).tolist())}
            for (a, b), r_ in tidx.items():
                de = val[oi[(a, b)]] if (a, b) in oi else np.nan
                drows.append((bed, hkey, noise, name, s_h, k1 - k0, seed, k0, k1, a, b,
                              float(truth.faces.area[r_] / UM ** 2),
                              float(truth.faces.displacement[r_] / UM), float(de / UM)))
    return drows, crows


DCOLS = ("bed", "hkey", "noise", "est", "s_over_h", "lag", "seed", "k0", "k1", "i", "j",
         "area_um2", "d_true_um", "d_est_um")
CCOLS = ("bed", "hkey", "noise", "est", "s_over_h", "seed", "state", "i", "j", "area_um2",
         "k_true_per_um", "k_est_per_um", "scale_um")


# ---------------------------------------------------------------------- analysis helpers
def read_faces(path):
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


def label(T):
    """Estimator label with its scale, e.g. mesh-lap-ray@1.41 or D1-l1local."""
    return np.array([e if not np.isfinite(s) else f"{e}@{s:g}"
                     for e, s in zip(T["est"], T["s_over_h"])])


def family(lbl):
    return lbl.split("@")[0]


def hval(hk):
    return float(max(HKEYS[hk]))


def wrms(e, w):
    w = w / w.sum()
    return float(np.sqrt((w * e ** 2).sum())), float((w * e).sum())


def boot(e, w, groups, rng, n_boot):
    """RMS and bias with 95% intervals: bootstrap over groups, then rows."""
    est = wrms(e, w)
    vals = []
    for _ in range(n_boot):
        pick = rng.integers(0, len(groups), len(groups))
        idx = np.concatenate([groups[p][rng.integers(0, len(groups[p]), len(groups[p]))]
                              for p in pick])
        vals.append(wrms(e[idx], w[idx]))
    lo, hi = np.percentile(vals, [2.5, 97.5], axis=0)
    return est, lo, hi


def paired(ea, eb, w, groups, rng, n_boot):
    """RMS of a and b and RMS(a) - RMS(b), 95% intervals (groups, then rows)."""
    def st(idx):
        ww = w[idx] / w[idx].sum()
        ra, rb = np.sqrt((ww * ea[idx] ** 2).sum()), np.sqrt((ww * eb[idx] ** 2).sum())
        return ra, rb, ra - rb
    est = st(np.arange(len(w)))
    vals = []
    for _ in range(n_boot):
        pick = rng.integers(0, len(groups), len(groups))
        vals.append(st(np.concatenate([groups[p][rng.integers(0, len(groups[p]),
                                                              len(groups[p]))]
                                       for p in pick])))
    lo, hi = np.percentile(vals, [2.5, 97.5], axis=0)
    return est, lo, hi


def groups_of(T, m, keys=("bed", "seed")):
    g = np.array(["/".join(str(T[k][i]) for k in keys) for i in np.flatnonzero(m)])
    u, inv = np.unique(g, return_inverse=True)
    return [np.flatnonzero(inv == k) for k in range(len(u))]


def curv_err(C, m):
    """Curvature error used throughout: relative on curved single faces (R/h axis), absolute
    per um elsewhere; weights 1 (curved) or face area."""
    sc = C["scale_um"][m]
    curved = np.isfinite(sc)
    e = C["k_est_per_um"][m] - C["k_true_per_um"][m]
    e = np.where(curved, e / np.abs(C["k_true_per_um"][m]), e)
    w = np.where(curved, 1.0, C["area_um2"][m])
    return e, w, curved


def regime_c(C):
    cls = np.array([R1.CLASS[b] for b in C["bed"]])
    return np.where(np.isfinite(C["scale_um"]), "curved",
                    np.where(cls == "network", "network", "flat"))


# ---------------------------------------------------------------------- analysis
def summaries(F, C, Fl, Cl):
    """Per (bed, hkey, noise, label, lag) displacement RMS/bias and per (bed, hkey, noise,
    label) curvature. `*_test` columns score seeds 1 and 2; `*_incl_sel_seed` columns pool
    seeds 0 to 2 and so include seed 0, on which the mesh s was selected."""
    dsum, csum = [], []
    test_d, test_c = F["seed"] > 0, C["seed"] > 0
    keyd = list(zip(F["bed"], F["hkey"], F["noise"], Fl, F["lag"]))
    idx = {}
    for q, k in enumerate(keyd):
        idx.setdefault(k, []).append(q)
    for k in sorted(idx):
        q = np.array(idx[k])
        q = q[np.isfinite(F["d_est_um"][q])]
        n_all = len(idx[k])
        row = dict(bed=k[0], hkey=k[1], noise=k[2], estimator=k[3], lag=int(k[4]),
                   n_faces=n_all, coverage=len(q) / n_all)
        for split, sel in (("test", test_d[q]), ("incl_sel_seed", np.ones(len(q), bool))):
            qq = q[sel]
            if len(qq) == 0:
                continue
            e = F["d_est_um"][qq] - F["d_true_um"][qq]
            r, b = wrms(e, F["area_um2"][qq])
            row[f"rms_um_{split}"], row[f"bias_um_{split}"] = r, b
        dt = np.abs(F["d_true_um"][q])
        row["abs_d_over_h"] = float(np.average(dt, weights=F["area_um2"][q]) / hval(k[1])) \
            if len(q) else np.nan
        dsum.append(row)
    keyc = list(zip(C["bed"], C["hkey"], C["noise"], Cl))
    idx = {}
    for q, k in enumerate(keyc):
        idx.setdefault(k, []).append(q)
    for k in sorted(idx):
        q = np.array(idx[k])
        n_all = len(q)
        q = q[np.isfinite(C["k_est_per_um"][q])]
        row = dict(bed=k[0], hkey=k[1], noise=k[2], estimator=k[3], n_faces=n_all,
                   coverage=len(q) / n_all)
        for split, sel in (("test", test_c[q]), ("incl_sel_seed", np.ones(len(q), bool))):
            qq = q[sel]
            if len(qq) == 0:
                continue
            m = np.zeros(len(C["bed"]), bool); m[qq] = True
            e, w, curved = curv_err(C, m)
            r, b = wrms(e, w)
            row[f"rms_{split}"], row[f"bias_{split}"] = r, b
            row["unit"] = "relative" if curved.all() else "per_um"
        csum.append(row)
    return dsum, csum


def select(F, C, Fl, Cl):
    """Per (hkey, noise, family): the s with the lowest pooled RMS on seed 0.

    Displacement: area-weighted RMS over every bed and lag, on the faces each candidate s
    estimates (no restriction to faces common to every s).
    Curvature: the quadratic mean of three per-regime RMS values, curved single faces
    (relative error), network and flat faces (absolute error per um), with no normalisation
    between regimes and again no common-face restriction. Relative errors on curved faces
    (order 1e-2) are an order of magnitude or more above the per-um errors on network and
    flat faces (order 1e-3), so the score, and hence the selected s, is dominated by the
    curved faces."""
    out = []
    for quant, T, L in (("displacement", F, Fl), ("curvature", C, Cl)):
        fams = sorted({family(x) for x in L if "@" in x})
        for hk in HKEYS:
            for nz in sorted(set(T["noise"].tolist())):
                for fam in fams:
                    m0 = ((T["hkey"] == hk) & (T["noise"] == nz) & (T["seed"] == 0)
                          & np.array([family(x) == fam for x in L]))
                    if not m0.any():
                        continue
                    svals = sorted(set(T["s_over_h"][m0].tolist()))
                    scores = {}
                    for s in svals:
                        m = m0 & (T["s_over_h"] == s)
                        if quant == "displacement":
                            m &= np.isfinite(T["d_est_um"])
                            e = T["d_est_um"][m] - T["d_true_um"][m]
                            scores[s] = wrms(e, T["area_um2"][m])[0]
                        else:
                            m &= np.isfinite(T["k_est_per_um"])
                            reg = regime_c(T)
                            parts = []
                            for rg in ("curved", "network", "flat"):
                                mm = m & (reg == rg)
                                if mm.sum() < 3:
                                    continue
                                e, w, _ = curv_err(T, mm)
                                parts.append(wrms(e, w)[0])
                            scores[s] = float(np.sqrt(np.mean(np.square(parts))))
                    s_best = min(scores, key=scores.get)
                    out.append(dict(quantity=quant, hkey=hk, noise=nz, family=fam,
                                    s_over_h_selected=s_best,
                                    score_seed0=scores[s_best],
                                    scores_seed0=";".join(f"{s:g}:{v:.4g}"
                                                          for s, v in scores.items())))
    return out


def chosen_labels(sel, quant, hk, nz):
    return {r["family"]: f"{r['family']}@{r['s_over_h_selected']:g}" for r in sel
            if r["quantity"] == quant and r["hkey"] == hk and r["noise"] == nz}


def maps(F, C, Fl, Cl, sel, n_boot, rng):
    """Error maps on the test seeds at the selected s: displacement by |d|/h bin (all beds,
    noise 0) and curvature by R/h bin and regime, per hkey."""
    out = []
    for hk in HKEYS:
        ch = chosen_labels(sel, "displacement", hk, 0.0)
        ests = sorted({x for x in Fl if "@" not in x} | set(ch.values()))
        b = np.digitize(np.abs(F["d_true_um"]) / hval(hk), BINS) - 1
        for bi in range(len(BINS) - 1):
            for est in ests:
                m = ((F["hkey"] == hk) & (F["noise"] == 0) & (F["seed"] > 0) & (Fl == est)
                     & (b == bi) & np.isfinite(F["d_est_um"]))
                if m.sum() < 5:
                    continue
                e = (F["d_est_um"] - F["d_true_um"])[m]
                (r, bias), lo, hi = boot(e, F["area_um2"][m], groups_of(F, m), rng, n_boot)
                out.append(dict(quantity="displacement", hkey=hk, regime="all",
                                bin_lo=BINS[bi], bin_hi=BINS[bi + 1] if BINS[bi + 1] < 1e8
                                else "inf", estimator=est, n=int(m.sum()), rms=r,
                                rms_lo=lo[0], rms_hi=hi[0], bias=bias, unit="um"))
        ch = chosen_labels(sel, "curvature", hk, 0.0)
        ests = sorted({x for x in Cl if "@" not in x} | set(ch.values()))
        reg = regime_c(C)
        rh = C["scale_um"] / hval(hk)
        b = np.digitize(np.nan_to_num(rh, nan=-1), RH_BINS) - 1
        for rg in ("curved", "network", "flat"):
            for bi in (range(len(RH_BINS) - 1) if rg == "curved" else [None]):
                for est in ests:
                    m = ((C["hkey"] == hk) & (C["noise"] == 0) & (C["seed"] > 0) & (Cl == est)
                         & (reg == rg) & np.isfinite(C["k_est_per_um"]))
                    if bi is not None:
                        m &= b == bi
                    if m.sum() < 3:
                        continue
                    e, w, _ = curv_err(C, m)
                    (r, bias), lo, hi = boot(e, w, groups_of(C, m), rng, n_boot)
                    out.append(dict(quantity="curvature", hkey=hk, regime=rg,
                                    bin_lo=RH_BINS[bi] if bi is not None else "",
                                    bin_hi=(RH_BINS[bi + 1] if RH_BINS[bi + 1] < 1e8 else "inf")
                                    if bi is not None else "",
                                    estimator=est, n=int(m.sum()), rms=r, rms_lo=lo[0],
                                    rms_hi=hi[0], bias=bias,
                                    unit="relative" if rg == "curved" else "per_um"))
    return out


def assumptions(F, C, Fl, Cl, sel, n_boot, rng):
    """Paired tests on the test seeds (same faces, lags, seeds):
    A3 lap-pin vs lap (junction beds), A5 ray-A5 vs ray (lap), A6 noise 0.2 vs 0 (c4, noise
    beds; matched by bed, seed, lag, face), A4 lag analysis (window of states 0..3:
    least-squares per-interval displacement, mean of lag 1, full span / 3, against the truth
    per-interval mean)."""
    out = []
    dkey = ("bed", "hkey", "noise", "lag", "seed", "k0", "k1", "i", "j")

    def index(T, m, keys):
        return {tuple(T[k][q] for k in keys): q for q in np.flatnonzero(m)}

    def pair_rows(lab_a, lab_b, extra_a=None, extra_b=None, where=None, tag="", hk="c4",
                  r_rng=None):
        ma = (F["seed"] > 0) & (Fl == lab_a) & np.isfinite(F["d_est_um"]) & (F["hkey"] == hk)
        mb = (F["seed"] > 0) & (Fl == lab_b) & np.isfinite(F["d_est_um"]) & (F["hkey"] == hk)
        if extra_a is not None:
            ma &= extra_a
        if extra_b is not None:
            mb &= extra_b
        if where is not None:
            ma &= where; mb &= where
        keys = [k for k in dkey if k != "noise"]
        ia, ib = index(F, ma, keys), index(F, mb, keys)
        common = sorted(set(ia) & set(ib))
        if len(common) < 5:
            return None
        qa = np.array([ia[c] for c in common]); qb = np.array([ib[c] for c in common])
        ea = F["d_est_um"][qa] - F["d_true_um"][qa]
        eb = F["d_est_um"][qb] - F["d_true_um"][qb]
        mm = np.zeros(len(F["bed"]), bool); mm[qa] = True
        g = groups_of(F, mm)
        pos = {q: k for k, q in enumerate(qa)}
        g = [np.array([pos[q] for q in np.flatnonzero(mm)[gg]]) for gg in g]
        (ra, rb, d), lo, hi = paired(ea, eb, F["area_um2"][qa], g,
                                     rng if r_rng is None else r_rng, n_boot)
        cls = np.array([R1.CLASS[b] for b in F["bed"][qa]])
        return dict(test=tag, hkey=hk, a=lab_a, b=lab_b, n=len(common), rms_a=ra,
                    rms_b=rb, diff=d, diff_lo=lo[2], diff_hi=hi[2],
                    verdict="a better" if hi[2] < 0 else "b better" if lo[2] > 0 else "tie",
                    share_network=float(np.mean(cls == "network")),
                    share_junction_beds=float(np.mean(np.isin(F["bed"][qa], JUNCTION_BEDS))))

    for hk in HKEYS:
        chd = chosen_labels(sel, "displacement", hk, 0.0)
        jb = np.isin(F["bed"], JUNCTION_BEDS)
        nz0 = F["noise"] == 0
        if "mesh-lap-pin-ray" in chd and "mesh-lap-ray" in chd:
            for s in FLOW_S:
                r = pair_rows(f"mesh-lap-pin-ray@{s:g}", f"mesh-lap-ray@{s:g}", where=jb & nz0,
                              tag="A3 pin vs free (displacement, junction beds)", hk=hk)
                if r:
                    out.append(dict(r, s_over_h=s))
        for s in FLOW_S:
            r = pair_rows(f"mesh-lap-ray-A5@{s:g}", f"mesh-lap-ray@{s:g}", where=nz0,
                          tag="A5 volume-consistent vs plain (lap ray)", hk=hk)
            if r:
                out.append(dict(r, s_over_h=s))
        r = pair_rows("D1-l1local", chd.get("mesh-lap-ray", ""), where=nz0,
                      tag="reference: D1 l1local vs lap ray at selected s", hk=hk)
        if r:
            out.append(dict(r, s_over_h=np.nan))
    # A6: same estimator, noise 0.2 vs 0 (c4, noise beds)
    nb = np.isin(F["bed"], NOISE_BEDS)
    ch0 = chosen_labels(sel, "displacement", "c4", 0.0)
    ch2 = chosen_labels(sel, "displacement", "c4", 0.2)
    for est in ["D1-l1local", "D1-l1face", "D4-ind-norm-1h"] + sorted(ch0.values()):
        r = pair_rows(est, est, extra_a=F["noise"] == 0.2, extra_b=F["noise"] == 0.0,
                      where=nb, tag="A6 label noise 0.2 vs 0 (c4, noise beds)", hk="c4")
        if r:
            out.append(dict(r, s_over_h=np.nan))
    for fam, l2 in ch2.items():
        l0 = ch0.get(fam)
        if l0 and l0 != l2:
            r = pair_rows(l2, l0, extra_a=F["noise"] == 0.2, extra_b=F["noise"] == 0.2,
                          where=nb, tag="A6 under noise: s selected under noise vs at p 0",
                          hk="c4")
            if r:
                out.append(dict(r, s_over_h=np.nan))
    # Reference rows added in review. They draw from their own generator so that the rows
    # above and below (and r2_flow_aniso.csv) keep their bootstrap streams.
    rr = np.random.default_rng(20261130)
    for hk in HKEYS:
        chd = chosen_labels(sel, "displacement", hk, 0.0)
        nz0 = F["noise"] == 0
        for fam in ("mesh-lap-ray", "mesh-taubin-ray"):
            if fam not in chd:
                continue
            for L in (1, 2, 3):
                r = pair_rows("D1-l1local", chd[fam], where=nz0 & (F["lag"] == L),
                              tag=f"reference per lag: D1 l1local vs {fam[5:]} at selected s",
                              hk=hk, r_rng=rr)
                if r:
                    out.append(dict(r, s_over_h=np.nan, lag=L))
    # D4 ind norm 1 h (its default mask: 3 sigma + B voxels from third grains and walls) vs
    # mesh lap ray at the selected s, on the beds without junctions; D4 runs at cubic spacings
    # only. sphR20 at h 4 starts at R/h 5 and shrinks, so it sits below D4's R/h floor of 5.
    jf = np.isin(F["bed"], ("sphR20", "sphR80", "plane_translate", "cylinder_shrink",
                            "t1_sphere")) & (F["noise"] == 0)
    for hk in ("c4", "c2"):
        chd = chosen_labels(sel, "displacement", hk, 0.0)
        if "mesh-lap-ray" not in chd:
            continue
        below = (F["bed"] == "sphR20") & (hval(hk) >= 4)
        sets = [("junction-free beds", jf, "includes sphR20 below the D4 R/h floor of 5"
                 if hk == "c4" else "")]
        if hk == "c4":
            sets += [("junction-free beds without sphR20", jf & ~below, ""),
                     ("sphR20 only", jf & below, "below the D4 R/h floor of 5")]
        for bset, where, note in sets:
            for lag in (1, "pooled"):
                w = where if lag == "pooled" else where & (F["lag"] == lag)
                r = pair_rows("D4-ind-norm-1h", chd["mesh-lap-ray"], where=w,
                              tag=f"reference: D4 ind norm 1 h vs lap ray at selected s, {bset}",
                              hk=hk, r_rng=rr)
                if r:
                    out.append(dict(r, s_over_h=np.nan, lag=lag, note=note))
    # A3 curvature: pin vs free on junction beds
    for hk in HKEYS:
        jb = np.isin(C["bed"], JUNCTION_BEDS) & (C["noise"] == 0) & (C["seed"] > 0) \
            & (C["hkey"] == hk)
        for s in FLOW_S:
            la, lb = f"mesh-lap-pin@{s:g}", f"mesh-lap@{s:g}"
            ma = jb & (Cl == la) & np.isfinite(C["k_est_per_um"])
            mb = jb & (Cl == lb) & np.isfinite(C["k_est_per_um"])
            keys = ("bed", "seed", "state", "i", "j")
            ia, ib = index(C, ma, keys), index(C, mb, keys)
            common = sorted(set(ia) & set(ib))
            if len(common) < 5:
                continue
            qa = np.array([ia[c] for c in common]); qb = np.array([ib[c] for c in common])
            ea = C["k_est_per_um"][qa] - C["k_true_per_um"][qa]
            eb = C["k_est_per_um"][qb] - C["k_true_per_um"][qb]
            mm = np.zeros(len(C["bed"]), bool); mm[qa] = True
            g = groups_of(C, mm)
            pos = {q: k for k, q in enumerate(qa)}
            g = [np.array([pos[q] for q in np.flatnonzero(mm)[gg]]) for gg in g]
            (ra, rb, d), lo, hi = paired(ea, eb, C["area_um2"][qa], g, rng, n_boot)
            out.append(dict(test="A3 pin vs free (curvature per um, junction beds)", hkey=hk,
                            a=la, b=lb, n=len(common), rms_a=ra, rms_b=rb, diff=d,
                            diff_lo=lo[2], diff_hi=hi[2], s_over_h=s,
                            verdict="a better" if hi[2] < 0 else "b better" if lo[2] > 0
                            else "tie"))
    # A4: lag analysis
    for hk in HKEYS:
        chd = chosen_labels(sel, "displacement", hk, 0.0)
        for est in ["D1-l1local", chd.get("mesh-lap-ray", "")]:
            m = ((F["hkey"] == hk) & (F["noise"] == 0) & (F["seed"] > 0) & (Fl == est))
            if not m.any():
                continue
            per = {}
            for q in np.flatnonzero(m):
                key = (F["bed"][q], int(F["seed"][q]), int(F["i"][q]), int(F["j"][q]))
                per.setdefault(key, {})[(int(F["k0"][q]), int(F["k1"][q]))] = q
            rows = {"ls": [], "lag1": [], "span": []}
            tr, ww, gk = [], [], []
            for key, d in per.items():
                if (0, 3) not in d or not all((k, k + 1) in d for k in range(3)):
                    continue
                est_d = {kk: F["d_est_um"][q] for kk, q in d.items()}
                if not all(np.isfinite(v) for v in est_d.values()):
                    continue
                t = F["d_true_um"][d[(0, 3)]] / 3
                rows["ls"].append(Q.lag_fit(est_d, 4) - t)
                rows["lag1"].append(np.mean([est_d[(k, k + 1)] for k in range(3)]) - t)
                rows["span"].append(est_d[(0, 3)] / 3 - t)
                tr.append(t); ww.append(F["area_um2"][d[(0, 3)]]); gk.append(f"{key[0]}/{key[1]}")
            if len(tr) < 5:
                continue
            ww = np.array(ww)
            u, inv = np.unique(gk, return_inverse=True)
            g = [np.flatnonzero(inv == k) for k in range(len(u))]
            for a, b in (("ls", "lag1"), ("ls", "span")):
                (ra, rb, d), lo, hi = paired(np.array(rows[a]), np.array(rows[b]), ww, g, rng,
                                             n_boot)
                out.append(dict(test=f"A4 lag analysis ({a} vs {b}), states 0..3", hkey=hk,
                                a=f"{est} {a}", b=f"{est} {b}", n=len(tr), rms_a=ra, rms_b=rb,
                                diff=d, diff_lo=lo[2], diff_hi=hi[2], s_over_h=np.nan,
                                verdict="a better" if hi[2] < 0 else "b better" if lo[2] > 0
                                else "tie"))
            # error per interval at lag L (noise floor shows as 1/L)
            for L in (1, 2, 3):
                mm = m & (F["lag"] == L) & np.isfinite(F["d_est_um"])
                e = (F["d_est_um"][mm] - F["d_true_um"][mm]) / L
                r, b_ = wrms(e, F["area_um2"][mm])
                out.append(dict(test="A4 error per interval at lag L", hkey=hk, a=est,
                                b=f"lag {L}", n=int(mm.sum()), rms_a=r, rms_b=np.nan,
                                diff=np.nan, diff_lo=np.nan, diff_hi=np.nan, s_over_h=np.nan,
                                verdict=""))
    return out


def aniso_flow(F, C, Fl, Cl, sel, n_boot, rng):
    """a4 minus c4 on the same beds, seeds, lags and faces (test seeds), at the c4-selected s:
    signed bias and RMS of displacement (um) and of curvature (relative on curved faces)."""
    out = []
    chd = chosen_labels(sel, "displacement", "c4", 0.0)
    chc = chosen_labels(sel, "curvature", "c4", 0.0)
    for quant, T, L, ests in (("displacement", F, Fl, ["D1-l1local", "D1-l1face"]
                               + sorted(chd.values())),
                              ("curvature", C, Cl, sorted(chc.values()))):
        keys = (("bed", "lag", "seed", "k0", "k1", "i", "j") if quant == "displacement"
                else ("bed", "seed", "state", "i", "j"))
        val = "d_est_um" if quant == "displacement" else "k_est_per_um"
        tru = "d_true_um" if quant == "displacement" else "k_true_per_um"
        for est in ests:
            for cls in ("all", "curved", "plane", "network"):
                ia, ib = {}, {}
                for hk, d in (("a4", ia), ("c4", ib)):
                    m = ((T["hkey"] == hk) & (T["noise"] == 0) & (T["seed"] > 0) & (L == est)
                         & np.isfinite(T[val]))
                    if cls != "all":
                        bc = np.array([R1.CLASS[b] for b in T["bed"]])
                        m &= ((bc == cls) if cls != "curved"
                              else np.isin(bc, ["isotropic", "confined"]))
                    for q in np.flatnonzero(m):
                        d[tuple(T[k][q] for k in keys)] = q
                common = sorted(set(ia) & set(ib))
                if len(common) < 5:
                    continue
                qa = np.array([ia[c] for c in common]); qb = np.array([ib[c] for c in common])
                ea, eb = T[val][qa] - T[tru][qa], T[val][qb] - T[tru][qb]
                unit = "um" if quant == "displacement" else "per_um"
                w = T["area_um2"][qa]
                if quant == "curvature" and cls == "curved":
                    # curved single faces only (scale known), relative errors
                    rel = np.isfinite(T["scale_um"][qa])
                    qa, qb, ea, eb = qa[rel], qb[rel], ea[rel], eb[rel]
                    ea, eb = ea / np.abs(T[tru][qa]), eb / np.abs(T[tru][qa])
                    w = np.ones(len(qa))
                    unit = "relative"
                    if len(qa) < 5:
                        continue
                gl = np.array([f"{T['bed'][q]}/{T['seed'][q]}" for q in qa])
                u, inv = np.unique(gl, return_inverse=True)
                g = [np.flatnonzero(inv == k) for k in range(len(u))]
                ww = w / w.sum()
                vals = []
                for _ in range(n_boot):
                    pick = rng.integers(0, len(g), len(g))
                    idx = np.concatenate([g[p][rng.integers(0, len(g[p]), len(g[p]))]
                                          for p in pick])
                    w2 = w[idx] / w[idx].sum()
                    vals.append(((w2 * ea[idx]).sum() - (w2 * eb[idx]).sum(),
                                 np.sqrt((w2 * ea[idx] ** 2).sum())
                                 - np.sqrt((w2 * eb[idx] ** 2).sum())))
                lo, hi = np.percentile(vals, [2.5, 97.5], axis=0)
                out.append(dict(quantity=quant, estimator=est, bed_class=cls, n=len(qa),
                                unit=unit,
                                bias_a4=(ww * ea).sum(), bias_c4=(ww * eb).sum(),
                                extra_bias=(ww * ea).sum() - (ww * eb).sum(),
                                extra_bias_lo=lo[0], extra_bias_hi=hi[0],
                                rms_a4=np.sqrt((ww * ea ** 2).sum()),
                                rms_c4=np.sqrt((ww * eb ** 2).sum()),
                                extra_rms_lo=lo[1], extra_rms_hi=hi[1]))
    return out


def plot_flow(maps_rows, sel, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.8))
    pal = ["#c0392b", "#2471a3", "#27ae60", "#8e44ad", "#d68910", "#17202a", "#7f8c8d",
           "#e84393"]
    keep = {"displacement": ("D1-l1local", "D1-l1face", "D4-ind-norm-1h", "mesh-lap-ray",
                             "mesh-taubin-ray", "mesh-lap-ray-A5"),
            "curvature": ("D3-off-r2h", "D3-off-r3h", "D4-indc-1.5h", "mesh-lap",
                          "mesh-taubin")}
    for a, quant, rg in ((ax[0], "displacement", "all"), (ax[1], "curvature", "curved")):
        for c, fam in enumerate(keep[quant]):
            for hk, ls in (("c4", "-"), ("c2", "--")):
                rr = [r for r in maps_rows if r["quantity"] == quant and r["regime"] == rg
                      and family(r["estimator"]) == fam and r["hkey"] == hk]
                if not rr:
                    continue
                hi_ = lambda r, d: (r["bin_hi"] if r["bin_hi"] != "inf" else d)
                x = [np.sqrt(max(r["bin_lo"], 0.1 if quant == "displacement" else 2.0)
                             * hi_(r, 8 if quant == "displacement" else 64)) for r in rr]
                lab = rr[0]["estimator"].replace("@", " s/h ")
                a.plot(x, [r["rms"] for r in rr], ls, marker="o", ms=3,
                       color=pal[c % len(pal)], label=f"{lab} (h {hval(hk):g})")
        a.set_xscale("log"); a.set_yscale("log")
        tk = [0.125, 0.25, 0.5, 1, 2, 4] if quant == "displacement" else [6, 12, 24, 48]
        a.set_xticks(tk, [f"{t:g}" for t in tk]); a.minorticks_off()
        a.legend(fontsize=6.5, frameon=False, ncol=2)
    ax[0].set_xlabel("|d| / h (bin centre)"); ax[0].set_ylabel("face displacement RMS (um)")
    ax[0].set_title("(a) displacement, flow beds, test seeds; solid h 4, dashed h 2",
                    fontsize=9)
    ax[1].set_xlabel("R / h (bin centre)"); ax[1].set_ylabel("face kappa relative RMS")
    ax[1].set_title("(b) curvature, curved faces, test seeds (s selected on seed 0)",
                    fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=100)
    plt.close(fig)


def flow_gate(dsum, csum, sel, mp, asm, an, n_tasks):
    return dict(design=dict(beds=list(BEDS), spacings=HKEYS, s_over_h=list(FLOW_S),
                            seeds=3, selection="seed 0", scoring="seeds 1 and 2",
                            noise_beds=list(NOISE_BEDS), noise=0.2, states=N_STATES),
                tasks=n_tasks,
                error_maps_rows=len(mp),
                selected=[{k: r[k] for k in ("quantity", "hkey", "noise", "family",
                                             "s_over_h_selected")} for r in sel],
                assumption_tests=len(asm), aniso_rows=len(an))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--t0", default="runs/t0/gt")
    ap.add_argument("--t1", default="runs/t1")
    ap.add_argument("--t1v", default="runs/t1v")
    ap.add_argument("--out", default="runs/r2")
    ap.add_argument("--results", default=str(REPO / "docs/boundary_motion/results"))
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--jobs", type=int, default=3)
    ap.add_argument("--n-boot", type=int, default=300)
    ap.add_argument("--only", default="")
    ap.add_argument("--hkeys", default="c4,c2,a4")
    ap.add_argument("--reanalyse", action="store_true")
    args = ap.parse_args()
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    res = Path(args.results); res.mkdir(parents=True, exist_ok=True)
    n_tasks = None
    if not args.reanalyse:
        beds = R1.load_beds(Path(args.t0), Path(args.t1), Path(args.t1v))
        use = [b for b in BEDS if not args.only or b in args.only.split(",")]
        tasks = []
        for hk in args.hkeys.split(","):
            for b in use:
                for nz in ((0.0, 0.2) if (hk == "c4" and b in NOISE_BEDS) else (0.0,)):
                    for s in range(args.seeds):
                        tasks.append((b, hk, nz, s, beds[b][1][:N_STATES]))
        tasks.sort(key=lambda t: -(t[4][0].domain["hi"][0] if t[4][0].domain else 0.16) ** 3
                   / np.prod(HKEYS[t[1]]))
        n_tasks = len(tasks)
        os.environ.setdefault("OMP_NUM_THREADS", "1")
        drows, crows = [], []
        t0 = time.perf_counter()
        with Pool(args.jobs) as pool:
            for k, (dr, cr) in enumerate(pool.imap_unordered(flow_task, tasks)):
                drows += dr; crows += cr
                print(f"{k + 1}/{len(tasks)} {time.perf_counter() - t0:.0f} s", flush=True)
        for fname, cols, rows in (("flow_disp.csv.gz", DCOLS, drows),
                                  ("flow_curv.csv.gz", CCOLS, crows)):
            lines = [",".join(str(S2._fmt(x)) for x in r) for r in rows]
            if (out / fname).exists():         # keep rows of spacings not run now
                run_h = set(args.hkeys.split(","))
                with gzip.open(out / fname, "rt") as fh:
                    lines += [ln for ln in fh.read().splitlines()[1:]
                              if ln.split(",")[1] not in run_h]
            lines = sorted(lines)
            with gzip.open(out / fname, "wt") as fh:
                fh.write(",".join(cols) + "\n")
                for ln in lines:
                    fh.write(ln + "\n")
        prev = {}
        if (out / "flow_tasks.txt").exists():
            for ln in (out / "flow_tasks.txt").read_text().split():
                k, v = ln.split("=")
                prev[k] = int(v)
        for hk in args.hkeys.split(","):
            prev[hk] = sum(1 for t in tasks if t[1] == hk)
        (out / "flow_tasks.txt").write_text("".join(f"{k}={v}\n" for k, v in sorted(prev.items())))
        n_tasks = sum(prev.values())
    else:
        n_tasks = sum(int(ln.split("=")[1]) for ln in
                      (out / "flow_tasks.txt").read_text().split())
    F, C = read_faces(out / "flow_disp.csv.gz"), read_faces(out / "flow_curv.csv.gz")
    for T in (F, C):
        for n in ("lag", "seed", "k0", "k1", "i", "j", "state"):
            if n in T:
                T[n] = T[n].astype(int)
    Fl, Cl = label(F), label(C)
    rng = np.random.default_rng(0)
    dsum, csum = summaries(F, C, Fl, Cl)
    sel = select(F, C, Fl, Cl)
    mp = maps(F, C, Fl, Cl, sel, args.n_boot, rng)
    asm = assumptions(F, C, Fl, Cl, sel, args.n_boot, rng)
    an = aniso_flow(F, C, Fl, Cl, sel, args.n_boot, rng)
    S2.write_csv(res / "r2_flow_disp.csv", dsum)
    S2.write_csv(res / "r2_flow_curv.csv", csum)
    S2.write_csv(res / "r2_flow_select.csv", sel)
    S2.write_csv(res / "r2_flow_maps.csv", mp)
    S2.write_csv(res / "r2_flow_assume.csv", asm)
    S2.write_csv(res / "r2_flow_aniso.csv", an)
    plot_flow(mp, sel, res / "r2_flow.png")
    S2.update_gate(res, "flow", flow_gate(dsum, csum, sel, mp, asm, an, n_tasks))


if __name__ == "__main__":
    main()
