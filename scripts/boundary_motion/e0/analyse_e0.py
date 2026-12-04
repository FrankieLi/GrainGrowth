"""E0 analysis (PLAN E0, config scripts/boundary_motion/e0/frozen_config.json).

    uv run --group dev python -W ignore scripts/boundary_motion/e0/analyse_e0.py step1
    uv run --group dev python -W ignore scripts/boundary_motion/e0/analyse_e0.py step2

step1 (T3a A and B only): the half-difference statistics against the full-resolution errors of
k^ (calibrated rim) and of the piece-ray displacement; the map M per size bin on A with grain
bootstrap intervals, the z scaling, and the held-out prediction on B. Writes
runs/e0/step1.json (`map_established`) and results/e0_step1_*.csv.

step2 (real data, geometry only; refuses unless step 1 established the map): the curvature
null per size and R/h bin against A, the displacement null, the dilution forecast for P0's bias
bar, the tier features against T3a A, T2 and H1, layers 22-45, and the label-noise level. No
velocity, mobility, class ratio or displacement-on-curvature regression on real data
(G-blind). Writes runs/e0/step2.json and results/e0_step2_*.csv.
"""
from __future__ import annotations

import argparse
import csv
import json
import pickle
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
OUT = ROOT / "runs" / "e0"
RES = ROOT / "docs" / "boundary_motion" / "results"
UM = 1e-3

from ggm.motion import e0  # noqa: E402
from ggm.motion.m1 import rcal  # noqa: E402

CFG = json.loads((HERE / "frozen_config.json").read_text())
M1C = json.loads((ROOT / CFG["m1c_config"]).read_text())
H = CFG["h_um"]
SB, SL = CFG["bins"]["size_h2"], CFG["bins"]["size_labels"]
RB, RL = CFG["bins"]["Rh"], CFG["bins"]["Rh_labels"]
NB = 200


# ---------------------------------------------------------------------- inputs
def calib(rim) -> dict:
    """{pair: (x 1/um calibrated or NaN, A/h^2, frozen single-state nvar)}."""
    ci, va = M1C["indicators"]["rim_raw"], M1C["validity"]
    A = rim["area"] / (H * UM) ** 2
    q = rim["q"]
    sc = np.asarray(ci["scale"])
    b = np.clip(np.searchsorted(ci["scale_bins"], np.nan_to_num(q, nan=1.0), side="right") - 1,
                0, len(sc) - 1)
    ok = np.isfinite(rim["kappa"]) & (q >= va["rim_q_min"]) & (A >= va["rim_area_min_h2"])
    x = np.where(ok, rim["kappa"] * UM / sc[b], np.nan)
    nz = M1C["noise_rim"]
    nv = rcal.rim_noise_sd(A, nz["c_per_um"], nz["p"]) ** 2
    return {tuple(map(int, p)): (xx, a, n) for p, xx, a, n in zip(rim["pair"], x, A, nv)}


def load_rec(ds, k):
    with open(OUT / ds / f"s{k}.pkl", "rb") as fh:
        return pickle.load(fh)


def truth_state(ds, k):
    from ggm.motion.t3 import t3b as T
    st = T.load_t3_state(ROOT / CFG["datasets"][ds]["states"].format(k=k))
    vf = T.valid_fraction(st)
    f = st.faces
    return st, {tuple(map(int, p)): (c * UM, a / UM ** 2, v, d / UM)
                for p, c, a, v, d in zip(f.pair, f.curvature, f.area, vf, f.displacement)}


def curv_rows(ds, ks, truth: bool):
    """Faces with a valid k^ in full, even and odd; with `truth`, also a valid truth."""
    R = []
    for k in ks:
        rec = load_rec(ds, k)
        C = {v: calib(rec["versions"][v]["rim"]) for v in ("full", "even", "odd")}
        cz = {v: {tuple(map(int, p)): c[0] for p, c in zip(rec["versions"][v]["rim"]["pair"],
                                                        rec["versions"][v]["centroid"])}
              for v in ("full",)}
        T = truth_state(ds, k)[1] if truth else {}
        for p, (xf, af, nf) in C["full"].items():
            if p not in C["even"] or p not in C["odd"]:
                continue
            xe, ae, ne = C["even"][p]
            xo, ao, no = C["odd"][p]
            if not (np.isfinite(xf) and np.isfinite(xe) and np.isfinite(xo)):
                continue
            kt = np.nan
            if truth:
                t = T.get(p)
                if t is None or not (np.isfinite(t[0]) and t[2] >= CFG["truth"]["min_valid"]
                                     and t[1] >= CFG["truth"]["min_area_um2"]):
                    continue
                kt = t[0]
            R.append((k, p[0], p[1], xf, xe, xo, kt, af, nf, ne, no, cz["full"][p]))
    a = np.array(R, float).reshape(-1, 12)
    D = {n: a[:, q] for q, n in enumerate(("k", "i", "j", "xf", "xe", "xo", "kt", "A", "nf",
                                            "ne", "no", "z"))}
    D["pair"] = a[:, 1:3].astype(int)
    D["zf"] = (D["xf"] - D["kt"]) / np.sqrt(D["nf"])
    D["zd"] = (D["xo"] - D["xe"]) / np.sqrt(D["ne"] + D["no"])
    D["ze"] = (D["xe"] - D["kt"]) / np.sqrt(D["ne"])
    D["zo"] = (D["xo"] - D["kt"]) / np.sqrt(D["no"])
    D["size"] = e0.bins_of(D["A"], SB)
    D["rh"] = e0.bins_of(1.0 / np.maximum(np.abs(D["xf"]), 1e-12) / H, RB)
    return D


def size_lookup(rec, pairs):
    C = {v: calib(rec["versions"][v]["rim"]) for v in ("full", "even", "odd")}
    out = []
    for p in map(lambda x: tuple(map(int, x)), pairs):
        if p in C["full"]:
            out.append(C["full"][p][1])
        else:
            a = [C[v][p][1] for v in ("even", "odd") if p in C[v]]
            out.append(np.mean(a) if a else np.nan)
    return np.array(out)


def null_rows(ds, ks, which="modelled"):
    R = []
    for k in ks:
        rec = load_rec(ds, k)
        n = rec[f"null_{which}"]
        A = size_lookup(rec, n["pair"])
        cz = {tuple(map(int, p)): c[0] for p, c in zip(rec["versions"]["full"]["rim"]["pair"],
                                                     rec["versions"]["full"]["centroid"])}
        for q, p in enumerate(map(lambda x: tuple(map(int, x)), n["pair"])):
            if np.isfinite(n["d"][q]) and np.isfinite(A[q]):
                R.append((k, p[0], p[1], n["d"][q] / UM, A[q], cz.get(p, np.nan)))
    a = np.array(R, float).reshape(-1, 6)
    D = {n: a[:, q] for q, n in enumerate(("k", "i", "j", "d0", "A", "z"))}
    D["pair"] = a[:, 1:3].astype(int)
    D["size"] = e0.bins_of(D["A"], SB)
    return D


def interval_rows(ds, ks):
    R = []
    for k in ks:
        iv = {}
        for v in ("full", "even", "odd"):
            with open(OUT / ds / f"iv_{v}_k{k}.pkl", "rb") as fh:
                o = pickle.load(fh)
            iv[v] = {tuple(map(int, p)): d / UM for p, d in zip(o["pair"], o["d"])}
        T = truth_state(ds, k)[1]
        rec0 = load_rec(ds, k - 1)
        ps = [p for p in iv["full"] if p in iv["even"] and p in iv["odd"] and p in T]
        A = size_lookup(rec0, ps)
        for p, a in zip(ps, A):
            vals = (iv["full"][p], iv["even"][p], iv["odd"][p], T[p][3])
            if np.all(np.isfinite(vals)) and np.isfinite(a):
                R.append((k, p[0], p[1], *vals, a))
    a = np.array(R, float).reshape(-1, 8)
    D = {n: a[:, q] for q, n in enumerate(("k", "i", "j", "df", "de", "do", "dt", "A"))}
    D["pair"] = a[:, 1:3].astype(int)
    D["ef"], D["ee"], D["eo"] = D["df"] - D["dt"], D["de"] - D["dt"], D["do"] - D["dt"]
    D["size"] = e0.bins_of(D["A"], SB)
    return D


# ---------------------------------------------------------------------- bootstrap
def draws(grains, n=NB, seed=159):
    out = []
    g = np.unique(grains)
    for b in range(n):
        rng = np.random.default_rng([seed, b])
        u, c = np.unique(rng.choice(g, len(g), replace=True), return_counts=True)
        out.append(dict(zip(u.tolist(), c.tolist())))
    return out


def wts(pairs, dr):
    return np.array([(dr.get(int(a), 0) + dr.get(int(b), 0)) / 2 for a, b in pairs], float)


def rvar(D, key, sel, w=None):
    return e0.robust_var(D[key][sel], None if w is None else w[sel])


def ci(a):
    a = np.asarray(a, float)
    a = a[np.isfinite(a)]
    return [float(np.percentile(a, 2.5)), float(np.percentile(a, 97.5))] if len(a) else [None,
                                                                                       None]


def binned(fn, groups, dr_list):
    """fn(sel_by_dataset: dict, w_by_dataset or None) -> dict of scalars, evaluated per bin on
    the point estimate and per bootstrap draw. groups: {label: {name: (D, sel)}}."""
    out = {}
    for lab, g in groups.items():
        est = fn({k: (D, s) for k, (D, s) in g.items()}, None)
        bs = [fn({k: (D, s) for k, (D, s) in g.items()},
                 {k: wts(D["pair"], dr[k] if isinstance(dr, dict) and k in dr else dr)
                  for k, (D, s) in g.items()}) for dr in dr_list]
        row = dict(bin=lab, **{f"n_{k}": int(s.sum()) for k, (D, s) in g.items()})
        row["_draws"] = {}
        for key, v in est.items():
            row[key] = v
            row[f"{key}_ci"] = ci([b[key] for b in bs])
            row["_draws"][key] = [b[key] for b in bs]
        out[lab] = row
    return out


# ---------------------------------------------------------------------- step 1
def step1():
    st, iv = CFG["sim_states"], CFG["sim_intervals"]
    K = {ds: curv_rows(ds, st, True) for ds in ("A", "B")}
    N = {ds: null_rows(ds, st) for ds in ("A", "B")}
    I = {ds: interval_rows(ds, iv) for ds in ("A", "B")}
    drA = draws(np.r_[K["A"]["pair"].ravel(), N["A"]["pair"].ravel(), I["A"]["pair"].ravel()])
    drB = draws(np.r_[K["B"]["pair"].ravel(), N["B"]["pair"].ravel(), I["B"]["pair"].ravel()],
                seed=160)

    def kfun(g, w):
        D, s = g["k"]
        ww = None if w is None else w["k"]
        qf, qd = rvar(D, "zf", s, ww), rvar(D, "zd", s, ww)
        qe, qo = rvar(D, "ze", s, ww), rvar(D, "zo", s, ww)
        return dict(Q_full=qf, Q_null=qd, Q_even=qe, Q_odd=qo, M=qf / qd,
                    Z=0.5 * (qe + qo) / qf, I=qd / (qe + qo),
                    corr_half_err=float(np.corrcoef(D["xe"][s] - D["kt"][s],
                                                    D["xo"][s] - D["kt"][s])[0, 1])
                    if s.sum() > 3 and w is None else np.nan,
                    var_full_plain=float(np.nanvar(D["zf"][s])) if w is None else np.nan,
                    var_null_plain=float(np.nanvar(D["zd"][s])) if w is None else np.nan)

    def yfun(g, w):
        (Dn, sn), (Di, si) = g["n"], g["i"]
        wn = None if w is None else w["n"]
        wi = None if w is None else w["i"]
        v0, vf = rvar(Dn, "d0", sn, wn), rvar(Di, "ef", si, wi)
        ve, vo = rvar(Di, "ee", si, wi), rvar(Di, "eo", si, wi)
        return dict(var_null=v0, var_full=vf, var_even=ve, var_odd=vo, M=vf / v0,
                    Z=0.5 * (ve + vo) / vf, I=v0 / (0.5 * (ve + vo)),
                    bias_null=float(np.mean(Dn["d0"][sn])) if w is None else np.nan,
                    bias_full=float(np.median(Di["ef"][si])) if w is None else np.nan)

    res = dict(curvature={}, displacement={})
    for ds, dr in (("A", drA), ("B", drB)):
        gk = {SL[b]: {"k": (K[ds], K[ds]["size"] == b)} for b in range(len(SL))}
        gk["all"] = {"k": (K[ds], np.ones(len(K[ds]["k"]), bool))}
        res["curvature"][ds] = binned(kfun, gk, dr)
        gr = {f"Rh {RL[b]}": {"k": (K[ds], K[ds]["rh"] == b)} for b in range(len(RL))}
        res["curvature"][ds + "_Rh"] = binned(kfun, gr, dr)
        gy = {SL[b]: {"n": (N[ds], N[ds]["size"] == b), "i": (I[ds], I[ds]["size"] == b)}
              for b in range(len(SL))}
        gy["all"] = {"n": (N[ds], np.ones(len(N[ds]["k"]), bool)),
                     "i": (I[ds], np.ones(len(I[ds]["k"]), bool))}
        res["displacement"][ds] = binned(yfun, gy, dr)
    # held-out prediction on B with A's map
    c2 = CFG["criteria"]["e2"]
    verdict = {}
    for qty, nkey, fkey, nA, nB in (("curvature", "Q_null", "Q_full", "n_k", "n_k"),
                                    ("displacement", "var_null", "var_full", "n_i", "n_i")):
        A_, B_ = res[qty]["A"], res[qty]["B"]
        tot = sum(A_[b][nA] for b in SL)
        rows, used, ok = [], 0, True
        for b in SL:
            pred = np.sqrt(A_[b]["M"] * B_[b][nkey] / B_[b][fkey]) \
                if np.isfinite(A_[b]["M"]) and B_[b][fkey] and np.isfinite(B_[b][fkey]) \
                else np.nan
            big = A_[b][nA] >= c2["min_rows"] and B_[b][nB] >= c2["min_rows"] and \
                (qty == "curvature" or (A_[b]["n_n"] >= c2["min_rows"]
                                        and B_[b]["n_n"] >= c2["min_rows"]))
            inside = bool(np.isfinite(pred) and c2["pred_lo"] <= pred <= c2["pred_hi"])
            if big:
                used += A_[b][nA]
                ok &= inside
            rows.append(dict(bin=b, judged=big, pred_over_obs_sd=float(pred), inside=inside,
                             M_A=A_[b]["M"], M_A_ci=A_[b]["M_ci"], n_A=A_[b][nA],
                             n_B=B_[b][nB]))
        share = used / max(tot, 1)
        verdict[qty] = dict(bins=rows, judged_row_share=share,
                            established=bool(ok and share >= c2["min_row_share"]))
    res["prediction_B"] = verdict
    res["map_established"] = bool(all(v["established"] for v in verdict.values()))
    res["rows"] = {ds: dict(curvature=int(len(K[ds]["k"])), null=int(len(N[ds]["k"])),
                            interval=int(len(I[ds]["k"]))) for ds in ("A", "B")}
    (OUT / "step1.json").write_text(json.dumps(res, indent=1, default=float) + "\n")
    flat = []
    for qty in ("curvature", "displacement"):
        for ds in res[qty]:
            for b, r in res[qty][ds].items():
                flat.append(dict(quantity=qty, dataset=ds,
                                 **{k: v for k, v in r.items() if k != "_draws"}))
    write_csv(RES / "e0_step1_map.csv", flat)
    write_csv(RES / "e0_step1_prediction.csv",
              [dict(quantity=q, **r) for q, v in verdict.items() for r in v["bins"]])
    print(json.dumps(dict(map_established=res["map_established"],
                          prediction={q: [(r["bin"], r["judged"],
                                           round(r["pred_over_obs_sd"], 3))
                                          for r in v["bins"]] for q, v in verdict.items()}),
                     indent=1))


# ---------------------------------------------------------------------- step 2 helpers
def state_features(rim, gid, gvol, ext, h_um=H):
    """Tier features of one measured state (geometry only)."""
    C = calib(rim)
    vol = dict(zip(np.asarray(gid).tolist(), np.asarray(gvol).tolist()))
    P = [p for p, c in C.items() if np.isfinite(c[0])]
    x = np.array([C[p][0] for p in P])
    A = np.array([C[p][1] for p in P])
    vi = np.array([vol.get(p[0], np.nan) for p in P])
    vj = np.array([vol.get(p[1], np.nan) for p in P])
    smaller = np.sign(x) != np.sign(vi - vj)
    lev = A * x ** 2
    wall = np.array([(p[0] in ext) or (p[1] in ext) for p in P]) if ext is not None \
        else np.zeros(len(P), bool)
    return dict(x=x, A=A, lev=lev, smaller=smaller, wall=wall,
                nv=np.array([C[p][2] for p in P]))


def features_summary(F):
    x, A, lev = (np.concatenate([f[k] for f in F]) for k in ("x", "A", "lev"))
    sm, wall = (np.concatenate([f[k] for f in F]) for k in ("smaller", "wall"))
    sb, rb = e0.bins_of(A, SB), e0.bins_of(1 / np.maximum(np.abs(x), 1e-12) / H, RB)
    out = dict(faces=int(len(x)), median_A_h2=float(np.median(A)),
               median_Rh=float(np.median(1 / np.maximum(np.abs(x), 1e-12) / H)))
    for b, l in enumerate(SL):
        out[f"size {l}"] = float(np.mean(sb == b))
    for b, l in enumerate(RL):
        out[f"Rh {l}"] = float(np.mean(rb == b))
    out["wall_frac"] = float(np.mean(wall))
    out["wall_lev_share"] = float(lev[wall].sum() / lev.sum())
    out["smaller_grows_lev_share"] = float(lev[sm].sum() / lev.sum())
    out["smaller_grows_frac"] = float(np.mean(sm))
    out["krms_robust_per_um"] = float(np.sqrt(e0.robust_var(x)))
    out["krms_plain_per_um"] = float(np.sqrt(np.mean(x ** 2)))
    return out


TIER_KEYS = [f"size {l}" for l in SL] + [f"Rh {l}" for l in RL] + ["wall_frac",
                                                                  "smaller_grows_lev_share"]


def label_noise_real():
    """Label-noise signatures of the real volume (raw labels, inside the mask)."""
    from ggm.motion.t3.start import fit_mask
    from ggm.motion.vexp import boundary_band
    d = np.load(ROOT / CFG["datasets"]["real"]["path"])
    lab0 = d["labels"].astype(np.int32)
    sp, org = np.asarray(d["spacing"], float), np.asarray(d["origin"], float)
    conf = d["conf"]
    mask = fit_mask(lab0, sp, org).grid(lab0.shape, sp, org)
    full, _ = e0.prep_labels(lab0, mask, CFG["split"]["min_voxels_full"])
    band = boundary_band(full) & mask
    inter = mask & ~band & (full > 0)
    unidx = mask & (lab0 == 0)
    idx = (lab0 > 0) & mask
    out = dict(band_voxels=int(band.sum()), interior_voxels=int(inter.sum()),
               unindexed_frac_band=float(unidx[band].mean()),
               unindexed_frac_interior=float(unidx[inter].mean()),
               missing_fraction_band_only=float(unidx[band].sum() / band.sum()),
               conf_band_q=np.percentile(conf[band & idx], [10, 25, 50, 75, 90]).tolist(),
               conf_interior_q=np.percentile(conf[inter & idx], [10, 25, 50, 75, 90]).tolist())
    lab_m = np.where(mask, lab0, 0)
    out.update(lonely_isolated(lab_m, boundary_band(lab_m)))
    return out


def lonely_isolated(lab, band):
    same = np.zeros(lab.shape, np.int8)
    for ax in range(3):
        a = np.moveaxis(lab, ax, 0)
        s = np.moveaxis(same, ax, 0)
        eq = (a[1:] == a[:-1]) & (a[1:] > 0)
        s[1:] += eq
        s[:-1] += eq
    sel = band & (lab > 0)
    return dict(lonely_rate=float(np.mean(same[sel] <= 1)),
                isolated_rate=float(np.mean(same[sel] == 0)))


def label_noise_calibration(ps=(0.0, 0.02, 0.05, 0.1, 0.15, 0.2, 0.3)):
    from ggm.motion.t3 import t3b as T
    from ggm.motion.vexp import _label_noise, boundary_band
    st = T.load_t3_state(ROOT / CFG["datasets"]["A"]["states"].format(k=0))
    v = T.placement_volume(st, (0, 0, 0), H * UM)
    out = []
    for p in ps:
        lab = v.labels
        band = boundary_band(lab)
        if p > 0:
            lab = _label_noise(lab, band, p, np.random.default_rng(1590))
        r = lonely_isolated(lab, boundary_band(lab))
        out.append(dict(p=p, **r))
    return out


# ---------------------------------------------------------------------- step 2
def step2():
    s1 = json.loads((OUT / "step1.json").read_text())
    if not s1.get("map_established"):
        sys.exit("step 1 map not established: stop rule")
    st = CFG["sim_states"]
    KA = curv_rows("A", st, False)
    KR = curv_rows("real", [0], False)
    NA, NR = null_rows("A", st), null_rows("real", [0])
    NAi, NRi = null_rows("A", st, "offset_ignored"), null_rows("real", [0], "offset_ignored")
    drA = draws(np.r_[KA["pair"].ravel(), NA["pair"].ravel()])
    drR = draws(np.r_[KR["pair"].ravel(), NR["pair"].ravel()], seed=161)
    mapK = {b: s1["curvature"]["A"][b] for b in SL}
    mapY = {b: s1["displacement"]["A"][b] for b in SL}

    def nullk(g, w):
        out = {}
        for nm, (D, s) in g.items():
            ww = None if w is None else w[nm]
            out[f"Q_null_{nm}"] = rvar(D, "zd", s, ww)
            out[f"krms_{nm}"] = float(np.sqrt(rvar(D, "xf", s, ww)))
            if w is None:
                lev = D["A"][s] * D["xf"][s] ** 2
                ag = np.sign(D["xe"][s]) == np.sign(D["xo"][s])
                out[f"sign_agree_{nm}"] = float(np.mean(ag))
                out[f"sign_agree_lev_{nm}"] = float(lev[ag].sum() / lev.sum())
                out[f"var_null_plain_{nm}"] = float(np.var(D["zd"][s]))
                out.update({f"{k}_{nm}": v for k, v in e0.tail_rates(D["zd"][s]).items()})
        out["F2"] = out["Q_null_real"] / out["Q_null_A"]
        return out

    def nully(g, w):
        out = {}
        for nm, (D, s) in g.items():
            ww = None if w is None else w[nm]
            out[f"var_d0_{nm}"] = rvar(D, "d0", s, ww)
            if w is None:
                a = D["A"][s]
                out[f"bias_mean_{nm}"] = float(np.average(D["d0"][s], weights=a))
                out[f"bias_median_{nm}"] = float(np.median(D["d0"][s]))
                out[f"var_d0_plain_{nm}"] = float(np.var(D["d0"][s]))
                out.update({f"{k}_{nm}": v for k, v in e0.tail_rates(D["d0"][s]).items()})
        out["F2_y"] = out["var_d0_real"] / out["var_d0_A"]
        return out

    dr_pair = [dict(A=a, real=r) for a, r in zip(drA, drR)]
    res = dict(curvature={}, displacement={}, offset_ignored={})
    gk = {SL[b]: dict(A=(KA, KA["size"] == b), real=(KR, KR["size"] == b))
          for b in range(len(SL))}
    gk["all"] = dict(A=(KA, np.ones(len(KA["k"]), bool)), real=(KR, np.ones(len(KR["k"]), bool)))
    res["curvature"]["size"] = binned(nullk, gk, dr_pair)
    gr = {f"Rh {RL[b]}": dict(A=(KA, KA["rh"] == b), real=(KR, KR["rh"] == b))
          for b in range(len(RL))}
    res["curvature"]["Rh"] = binned(nullk, gr, dr_pair)
    gy = {SL[b]: dict(A=(NA, NA["size"] == b), real=(NR, NR["size"] == b))
          for b in range(len(SL))}
    gy["all"] = dict(A=(NA, np.ones(len(NA["k"]), bool)), real=(NR, np.ones(len(NR["k"]), bool)))
    res["displacement"]["size"] = binned(nully, gy, dr_pair)
    gyi = {SL[b]: dict(A=(NAi, NAi["size"] == b), real=(NRi, NRi["size"] == b))
           for b in range(len(SL))}
    gyi["all"] = dict(A=(NAi, np.ones(len(NAi["k"]), bool)),
                      real=(NRi, np.ones(len(NRi["k"]), bool)))
    res["offset_ignored"]["size"] = binned(nully, gyi, dr_pair)
    # layers 22-45 (0-based 21-44) against the rest, by face centroid z (real data frame)
    zlo, zhi = (21 - 0.5) * H * UM, (44 + 0.5) * H * UM
    bad = {nm: (D["z"] >= zlo) & (D["z"] <= zhi) for nm, D in (("A", KA), ("real", KR))}
    badn = {nm: (D["z"] >= zlo) & (D["z"] <= zhi) for nm, D in (("A", NA), ("real", NR))}
    res["layers"] = dict(
        curvature=binned(nullk, {"layers 22-45": dict(A=(KA, bad["A"]), real=(KR, bad["real"])),
                                 "other layers": dict(A=(KA, ~bad["A"]),
                                                      real=(KR, ~bad["real"]))}, dr_pair),
        displacement=binned(nully, {"layers 22-45": dict(A=(NA, badn["A"]),
                                                         real=(NR, badn["real"])),
                                    "other layers": dict(A=(NA, ~badn["A"]),
                                                         real=(NR, ~badn["real"]))}, dr_pair))
    # predicted full-resolution noise of real data through A's map
    mapped = [b for b in SL if np.isfinite(mapK[b]["M"] or np.nan) and mapK[b]["n_k"] >= 20]

    def nearest(b):
        if b in mapped:
            return b
        i = SL.index(b)
        return min(mapped, key=lambda m: abs(SL.index(m) - i))
    pred = []
    for b in SL:
        r = res["curvature"]["size"][b]
        m = mapK[nearest(b)]
        y = res["displacement"]["size"][b]
        my = mapY[b]
        pred.append(dict(bin=b, map_bin=nearest(b), M_k=m["M"], M_k_ci=m["M_ci"],
                         Q_null_real=r["Q_null_real"], Q_null_A=r["Q_null_A"], F2=r["F2"],
                         F2_ci=r["F2_ci"], Q_full_real_pred=m["M"] * r["Q_null_real"],
                         Q_full_A=m["Q_full"],
                         M_y=my["M"], M_y_ci=my["M_ci"], var_d0_real=y["var_d0_real"],
                         var_d0_A=y["var_d0_A"], F2_y=y["F2_y"], F2_y_ci=y["F2_y_ci"],
                         sd_full_y_real_pred_um=float(np.sqrt(my["M"] * y["var_d0_real"]))
                         if np.isfinite(my["M"]) else np.nan,
                         sd_full_y_A_um=float(np.sqrt(my["var_full"]))))
    res["prediction_real"] = pred
    # tier features (geometry only) and the dilution forecast
    recR = load_rec("real", 0)
    FR = [state_features(recR["versions"]["full"]["rim"], recR["versions"]["full"]["grain_id"],
                         recR["versions"]["full"]["grain_vol"],
                         set(recR["versions"]["full"]["ext"]))]
    FA = []
    for k in st[1:]:
        r = load_rec("A", k)["versions"]["full"]
        FA.append(state_features(r["rim"], r["grain_id"], r["grain_vol"], set(r["ext"])))
    tiers = dict(real=features_summary(FR), T3b_A=features_summary(FA))
    for nm, d, pl in (("T2", ROOT / "runs/m1c", None), ("H1", ROOT / "runs/h1/m1c", None)):
        used = json.loads((d / "placements_used.json").read_text())["used"][:3]
        F = []
        for p in used:
            with open(d / f"t2_p{p}.pkl", "rb") as fh:
                m = pickle.load(fh)
            for s in m["states"]:
                F.append(state_features(s["rim"]["raw"], s["grain_id"], s["grain_vol"], None))
        tiers[nm] = features_summary(F)
        tiers[nm]["placements"] = used
    dist = {nm: float(sum(abs(tiers["real"][k] - tiers[nm][k]) for k in TIER_KEYS))
            for nm in ("T3b_A", "T2", "H1")}
    dist["T2/H1"] = 0.5 * (dist["T2"] + dist["H1"])
    res["tiers"] = dict(features=tiers, L1=dist,
                        nearer="T3b" if dist["T3b_A"] <= dist["T2/H1"] else "T2/H1")
    # dilution: frozen de-attenuation with true noise Q_full x nvar_model
    bins_d = M1C["fit"]["size_bins_h2"]

    def qmap(A, key):
        b = e0.bins_of(A, SB)
        return np.array([key(SL[q]) for q in b])
    xA = np.concatenate([f["x"] for f in FA])
    AA = np.concatenate([f["A"] for f in FA])
    nvA = np.concatenate([f["nv"] for f in FA])
    xR, AR, nvR = FR[0]["x"], FR[0]["A"], FR[0]["nv"]
    qA = qmap(AA, lambda b: mapK[nearest(b)]["Q_full"])
    qR = qmap(AR, lambda b: mapK[nearest(b)]["M"]
              * res["curvature"]["size"][b]["Q_null_real"])
    D_sim = e0.dilution_factor(xA, AA, nvA, qA * nvA, AA, bins_d)
    D_real = e0.dilution_factor(xR, AR, nvR, qR * nvR, AR, bins_d)
    D_sim_model = e0.dilution_factor(xA, AA, nvA, nvA, AA, bins_d)
    # check on A: direct attenuation slope with truth on truth-valid full-resolution rows
    KAt = curv_rows("A", st[1:], True)
    kap, _ = rcal.deattenuate(KAt["xf"], KAt["nf"], np.zeros(len(KAt["xf"]), int),
                              KAt["A"], KAt["A"], bins_d, n_cls=1,
                              min_rows=M1C["fit"]["min_rows"], s2_floor=M1C["fit"]["s2_floor"])
    w = KAt["A"]
    b_direct = float(np.sum(w * kap * KAt["kt"]) / np.sum(w * kap ** 2))
    qAt = qmap(KAt["A"], lambda b: mapK[nearest(b)]["Q_full"])
    b_model = e0.dilution_factor(KAt["xf"], w, KAt["nf"], qAt * KAt["nf"], KAt["A"], bins_d)
    # bootstrap of Delta: draw q takes A's map draws (M, Q_full; step 1) and the real draw of
    # Q_null_real (independent grain draws)
    deltas = []
    for q in range(NB):
        qRb = qmap(AR, lambda b: (mapK[nearest(b)]["_draws"]["M"][q]
                                  * res["curvature"]["size"][b]["_draws"]["Q_null_real"][q]))
        qAb = qmap(AA, lambda b: mapK[nearest(b)]["_draws"]["Q_full"][q])
        deltas.append(e0.dilution_factor(xR, AR, nvR, qRb * nvR, AR, bins_d)
                      / e0.dilution_factor(xA, AA, nvA, qAb * nvA, AA, bins_d) - 1)
    delta = D_real / D_sim - 1
    bar_lo, bar_hi = -7.4 + 100 * min(delta, 0), -3.2 + 100 * max(delta, 0)
    lev = AR * xR ** 2
    Lb = np.array([lev[e0.bins_of(AR, SB) == q].sum() for q in range(len(SL))]) / lev.sum()
    F2b = np.array([res["curvature"]["size"][b]["F2"] for b in SL])
    Fw = float(np.sqrt(np.nansum(Lb * F2b) / np.sum(Lb[np.isfinite(F2b)])))
    noise_share = dict(
        A_model=float(np.mean(1 - _lam(xA, AA, nvA, nvA, bins_d))),
        A_measured=float(np.mean(1 - _lam(xA, AA, nvA, qA * nvA, bins_d))),
        real_model=float(np.mean(1 - _lam(xR, AR, nvR, nvR, bins_d))),
        real_measured=float(np.mean(1 - _lam(xR, AR, nvR, qR * nvR, bins_d))))
    res["bias_bar"] = dict(D_sim=D_sim, D_real=D_real, D_sim_if_model_exact=D_sim_model,
                           check_A=dict(direct_slope=b_direct, model=b_model,
                                        rows=int(len(w))),
                           delta=delta, delta_ci=ci(deltas),
                           widened_bar_pct=[bar_lo, bar_hi],
                           W=(5.2 + 100 * abs(delta)) / 5.2,
                           leverage_share_by_size=dict(zip(SL, Lb.tolist())),
                           F_widening=Fw, noise_share=noise_share)
    # outlier rule
    yall = res["displacement"]["size"]["all"]
    rA, rR = yall["gt4_A"], yall["gt4_real"]
    keep = rR <= 2 * rA and rR <= 0.01
    res["outlier_rule"] = dict(rate_gt4_real=rR, rate_gt4_A=rA, rate_gt6_real=yall["gt6_real"],
                               rate_gt6_A=yall["gt6_A"], rate_gt3_real=yall["gt3_real"],
                               rate_gt3_A=yall["gt3_A"],
                               proposal="keep frozen broad background only" if keep else
                               "add pre-fit flag: |d0| > 4 robust sd of its size bin at either "
                               "end state; report with and without")
    res["label_noise"] = dict(real=label_noise_real(), calibration_A_s0=label_noise_calibration())
    cal = res["label_noise"]["calibration_A_s0"]
    lr = res["label_noise"]["real"]["lonely_rate"]
    pp = [c["p"] for c in cal]
    ll = [c["lonely_rate"] for c in cal]
    res["label_noise"]["p_est"] = float(np.interp(lr, ll, pp)) if ll[0] <= lr <= ll[-1] \
        else (f"outside the grid: real lonely rate {lr:.4f}, grid {ll[0]:.4f}-{ll[-1]:.4f}")
    res["rows"] = dict(curv_A=int(len(KA["k"])), curv_real=int(len(KR["k"])),
                       null_A=int(len(NA["k"])), null_real=int(len(NR["k"])))
    res["prep_real"] = recR["prep"]
    res["mesh_real"] = {v: recR["versions"][v]["mesh_stats"] for v in ("full", "even", "odd")}
    (OUT / "step2.json").write_text(json.dumps(res, indent=1, default=float) + "\n")
    flat = []
    nod = lambda r: {k: v for k, v in r.items() if k != "_draws"}   # noqa: E731
    for grp in ("size", "Rh"):
        for b, r in res["curvature"][grp].items():
            flat.append(dict(group=grp, **nod(r)))
    for b, r in res["layers"]["curvature"].items():
        flat.append(dict(group="layers", **nod(r)))
    write_csv(RES / "e0_step2_curvature.csv", flat)
    flat = [dict(group="modelled", **nod(r)) for r in res["displacement"]["size"].values()]
    flat += [dict(group="offset ignored", **nod(r))
             for r in res["offset_ignored"]["size"].values()]
    flat += [dict(group="layers", **nod(r)) for r in res["layers"]["displacement"].values()]
    write_csv(RES / "e0_step2_displacement.csv", flat)
    write_csv(RES / "e0_step2_prediction.csv", pred)
    write_csv(RES / "e0_step2_tiers.csv", [dict(dataset=k, L1=dist.get(k), **v)
                                           for k, v in tiers.items()])
    summ = {k: res[k] for k in ("tiers", "bias_bar", "outlier_rule", "label_noise", "rows",
                                "prep_real")}
    summ["tiers"] = dict(L1=dist, nearer=res["tiers"]["nearer"])
    (RES / "e0_summary.json").write_text(json.dumps(dict(step1=dict(
        map_established=s1["map_established"], prediction_B=s1["prediction_B"]),
        step2=summ), indent=1, default=float) + "\n")
    print(json.dumps(summ, indent=1, default=float))


def _lam(x, A, nm, nt, bins, s2_floor=0.05):
    """Per-row de-attenuation weight lambda = S_m^2 / (S_m^2 + n) of the frozen moments, with
    n the noise variance `nt` (model or measured) and S_m^2 from var x - mean nt."""
    b = e0.bins_of(A, bins)
    lam = np.full(len(x), np.nan)
    for q in range(len(bins) - 1):
        s = b == q
        if s.sum() < 3:
            continue
        mu = np.average(x[s], weights=A[s])
        vx = np.average((x[s] - mu) ** 2, weights=A[s])
        s2 = max(vx - np.average(nt[s], weights=A[s]), s2_floor * vx)
        lam[s] = s2 / (s2 + nt[s])
    return lam


def write_csv(path, rows):
    if not rows:
        return
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, keys)
        w.writeheader()
        for r in rows:
            w.writerow({k: (json.dumps(v) if isinstance(v, (list, dict)) else
                            (f"{v:.6g}" if isinstance(v, float) else v))
                        for k, v in r.items()})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=("step1", "step2"))
    a = ap.parse_args()
    step1() if a.step == "step1" else step2()


if __name__ == "__main__":
    main()
