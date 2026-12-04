"""X1 helpers: light state reader, slope ladder, telescoped terms, truth-definition detail and
curvature-model localization (see diagnose_x1.py)."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from ggm.motion.m1 import rcal
from ggm.motion.m1.fit import grain_weights  # noqa: F401  (re-exported)

UM = 1e-3
TERMS = ("row", "truth", "truth_avg", "truth_trap", "disp", "curv", "estimator", "total")


def sub(D, s):
    return {k: v[s] for k, v in D.items()}


def slope0(y, x, w):
    ok = np.isfinite(x) & np.isfinite(y) & np.isfinite(w)
    return float(np.sum(w[ok] * x[ok] * y[ok]) / np.sum(w[ok] * x[ok] ** 2))


def slope_cls(y, x, w, cls):
    return np.array([slope0(y[cls == c], x[cls == c], w[cls == c]) for c in range(3)])


# ---------------------------------------------------------------------- states
def load_faces(path, model=None, labels=False) -> dict:
    """Face arrays (um, min) of a groundtruth state without loading the fine labels (unless
    `labels`, then only to find grains touching label 0 or the box)."""
    base = Path(path)
    hdr = json.loads(base.with_suffix(".json").read_text())
    notes = json.loads(hdr["notes"])
    z = np.load(base.with_suffix(".npz"))
    f = {k.split("/", 1)[1]: z[k] for k in z.files if k.startswith("faces/")}
    g = {k.split("/", 1)[1]: z[k] for k in z.files if k.startswith("grains/")}
    cls = f["cls"].astype(int)
    if model is not None:
        from ggm.motion.properties import PropertyModel
        pm = PropertyModel.from_dict(model)
        lut = {int(i): q for i, q in zip(g["grain_id"], g["quat"])}
        q1 = np.array([lut[int(a)] for a in f["pair"][:, 0]])
        q2 = np.array([lut[int(b)] for b in f["pair"][:, 1]])
        cls = np.asarray(pm.classify(q1, q2), int)
    out = dict(pair=f["pair"].astype(np.int64), area=f["area"] / UM ** 2,
               v=f["velocity"] / UM, kap=f["curvature"] * UM, cls=cls,
               vf=np.array(notes["face_curvature_valid_fraction"], float),
               vol=dict(zip(g["grain_id"].tolist(), (g["volume"] / UM ** 3).tolist())),
               time=float(hdr["time"]), window_steps=int(notes.get("rate_window_steps", 4)),
               step_dt=float(notes["kernel"]["dt"]), ext=None)
    if labels:
        from ggm.motion.t3.t3b import exterior_grains
        out["ext"] = exterior_grains(z["fine/labels"])
    return out


def readback(S, min_area=4.0, min_valid=0.2):
    X, Y, W, C, P = [], [], [], [], []
    for s in S:
        ok = np.isfinite(s["kap"]) & (s["vf"] >= min_valid) & (s["area"] >= min_area)
        X.append(s["kap"][ok]); Y.append(s["v"][ok]); W.append(s["area"][ok])
        C.append(s["cls"][ok]); P.append(s["pair"][ok])
    return {k: np.concatenate(v) for k, v in dict(x=X, y=Y, w=W, cls=C, pair=P).items()}


# ---------------------------------------------------------------------- ladder
def ladder(A, w) -> dict:
    """Truth slopes on the estimator's rows and weights (per class)."""
    c = A["cls"]
    xm = np.nanmean(np.stack([A["t_kap0"], A["t_kap1"]]), 0)
    vm = np.nanmean(np.stack([A["t_v0"], A["t_v1"]]), 0)
    yt = A["t_disp"] / A["dt"]
    cc, ww = np.r_[c, c], np.r_[w, w]
    return dict(
        RR=slope_cls(np.r_[A["t_v0"], A["t_v1"]], np.r_[A["t_kap0"], A["t_kap1"]], ww, cc),
        RR0=slope_cls(A["t_v0"], A["t_kap0"], w, c),
        RR1=slope_cls(A["t_v1"], A["t_kap1"], w, c),
        VM=slope_cls(vm, xm, w, c),
        M=slope_cls(yt, xm, w, c))


def terms(m) -> dict:
    """Ratios minus 1 (percent) and log terms (percent) of the telescoped decomposition."""
    r = dict(row=m["RR"] / m["TF"], truth=m["M"] / m["RR"], truth_avg=m["VM"] / m["RR"],
             truth_trap=m["M"] / m["VM"], disp=m["Hx"] / m["M"], curv=m["H"] / m["Hx"],
             estimator=m["H"] / m["M"], total=m["H"] / m["TF"])
    out = {k: (100 * (np.asarray(v) - 1)).tolist() for k, v in r.items()}
    out["log"] = {k: (100 * np.log(np.asarray(v))).tolist() for k, v in r.items()}
    add = sum(100 * (np.asarray(r[k]) - 1) for k in ("row", "truth", "disp", "curv"))
    out["sum_of_terms"] = add.tolist()
    out["residual_additive"] = (100 * (np.asarray(r["total"]) - 1) - add).tolist()
    return out


def terms_ci(draws) -> dict:
    out = {}
    T = {k: [] for k in TERMS}
    for d in draws:
        T["row"].append(d["row_rr"] / d["row_tf"])
        T["truth"].append(d["M"] / d["RR"])
        T["truth_avg"].append(d["VM"] / d["RR"])
        T["truth_trap"].append(d["M"] / d["VM"])
        T["disp"].append(d["Hx"] / d["M"])
        T["curv"].append(d["H"] / d["Hx"])
        T["estimator"].append(d["H"] / d["M"])
        T["total"].append(d["H"] / d["M"] * d["M"] / d["RR"] * d["row_rr"] / d["row_tf"])
    for k, v in T.items():
        v = 100 * (np.array(v) - 1)
        out[k] = dict(lo=np.nanpercentile(v, 2.5, axis=0).tolist(),
                      hi=np.nanpercentile(v, 97.5, axis=0).tolist(),
                      n=int(np.isfinite(v[:, 0]).sum()))
    return out


# ---------------------------------------------------------------------- headline
def headline(A, cfg, w, vb=None):
    f = cfg["fit"]
    vb = rcal.broad_vb(A["y_piece"]) if vb is None else vb
    return rcal.fit_rc(A["x_rim_raw"], A["nvar"], A["y_piece"], A["cls"], A["size"], w=w,
                       bins=f["size_bins_h2"], min_rows=f["min_rows"], s2_floor=f["s2_floor"],
                       outlier=True, mode_var="hom", vb_min=vb)


# ---------------------------------------------------------------------- truth definition
def _lut(s):
    return {(int(a), int(b)): q for q, (a, b) in enumerate(s["pair"])}


def truth_detail(A, w, S, cfg) -> dict:
    c = A["cls"]
    k = A["k"].astype(int)
    vbar = A["t_disp"] / A["dt"]
    vend = 0.5 * (A["t_v0"] + A["t_v1"])
    xm = np.nanmean(np.stack([A["t_kap0"], A["t_kap1"]]), 0)
    out = {}
    # convexity of v(t): mean of the end values against the interval mean
    ok = np.isfinite(vbar) & np.isfinite(vend) & (np.abs(vend) > 0)
    out["frac_area_vend_gt_vbar_abs"] = float(np.sum(w[ok] * (np.abs(vend[ok]) > np.abs(vbar[ok])))
                                              / np.sum(w[ok]))
    out["median_rel_excess"] = float(np.median((np.abs(vend[ok]) - np.abs(vbar[ok]))
                                               / np.abs(vend[ok])))
    # quadratic v(t) through v0, v1 and the interval mean: v'' = 6 (vend - vbar) / dt^2;
    # a centred window W reads v(t) + v'' W^2 / 12
    W = np.array([S[kk]["window_steps"] * S[kk]["step_dt"] for kk in range(len(S))])
    out["rate_window_min"] = W.tolist()
    out["state_time_min"] = [s["time"] for s in S]
    curv2 = 6 * (vend - vbar) / A["dt"] ** 2
    Wr = W[np.clip(k, 0, len(W) - 1)]
    corr = curv2 * Wr ** 2 / 12
    v0c, v1c = A["t_v0"] - corr, A["t_v1"] - corr
    cc, ww = np.r_[c, c], np.r_[w, w]
    rr = slope_cls(np.r_[A["t_v0"], A["t_v1"]], np.r_[A["t_kap0"], A["t_kap1"]], ww, cc)
    rrc = slope_cls(np.r_[v0c, v1c], np.r_[A["t_kap0"], A["t_kap1"]], ww, cc)
    out["window_effect_on_RR_pct"] = (100 * (rr / rrc - 1)).tolist()
    out["window_to_trapezoid_ratio"] = float(np.median(Wr ** 2 / (2 * A["dt"] ** 2)))
    # per interval
    per = []
    for kk in sorted(set(k.tolist())):
        s = k == kk
        L = ladder(sub(A, s), w[s])
        per.append(dict(k=kk, dt=float(np.median(A["dt"][s])), rows=int(s.sum()),
                        RR0=L["RR0"].tolist(), RR1=L["RR1"].tolist(), VM=L["VM"].tolist(),
                        M=L["M"].tolist(), RR=L["RR"].tolist(),
                        end1_over_end0_pct=(100 * (L["RR1"] / L["RR0"] - 1)).tolist(),
                        trap_pct=(100 * (L["M"] / L["VM"] - 1)).tolist()))
    out["per_interval"] = per
    # per state: full read-back (time trend) against the state's rows as end 1 / end 0
    st = []
    for q, s in enumerate(S):
        okf = np.isfinite(s["kap"]) & (s["vf"] >= 0.2) & (s["area"] >= 64)
        full = slope_cls(s["v"][okf], s["kap"][okf], s["area"][okf], s["cls"][okf])
        e1 = k == q          # rows whose interval ends at state q
        e0 = k == q + 1      # rows whose interval starts at state q
        st.append(dict(state=q, full_a64=full.tolist(),
                       as_end1=slope_cls(A["t_v1"][e1], A["t_kap1"][e1], w[e1], c[e1]).tolist()
                       if e1.any() else None,
                       as_end0=slope_cls(A["t_v0"][e0], A["t_kap0"][e0], w[e0], c[e0]).tolist()
                       if e0.any() else None))
    out["per_state"] = st
    # per state, all faces (a64): faces present at the next state (survive) against faces gone
    # by then, and faces present at the previous state against newborn ones
    fate = []
    for q, s in enumerate(S):
        okf = np.isfinite(s["kap"]) & (s["vf"] >= 0.2) & (s["area"] >= 64)
        P = [tuple(map(int, p)) for p in s["pair"]]
        d = dict(state=q)
        for nm, other in (("next", q + 1), ("prev", q - 1)):
            if not 0 <= other < len(S):
                continue
            there = set(_lut(S[other]))
            inn = np.array([p in there for p in P])
            for lab, m in (("present", inn), ("absent", ~inn)):
                sel = okf & m
                d[f"{nm}_{lab}"] = slope_cls(s["v"][sel], s["kap"][sel], s["area"][sel],
                                             s["cls"][sel]).tolist()
                d[f"{nm}_{lab}_faces"] = [int((sel & (s["cls"] == c)).sum()) for c in range(3)]
        fate.append(d)
    out["per_state_fate"] = fate
    # trapezoid term M / VM - 1 = sum w (vbar - vend) xm / sum w vend xm (per class), split
    # over rows by the relative change of the end velocities |v1 - v0| / |vend|
    rel = np.abs(A["t_v1"] - A["t_v0"]) / np.maximum(np.abs(vend), 1e-12)
    edges = np.array([0, 0.25, 0.5, 1.0, np.inf])
    lab = np.clip(np.searchsorted(edges, rel, side="right") - 1, 0, len(edges) - 2)
    good = np.isfinite(vbar) & np.isfinite(vend) & np.isfinite(xm)
    tr = []
    for cl in range(3):
        s0 = good & (c == cl)
        den = np.sum(w[s0] * vend[s0] * xm[s0])
        for q in range(len(edges) - 1):
            s1 = s0 & (lab == q)
            tr.append(dict(cls=cl, rel_change=f"{edges[q]:g}-{edges[q + 1]:g}",
                           rows_frac=float(s1.sum() / max(s0.sum(), 1)),
                           k2_frac=float(np.sum(w[s1] * xm[s1] ** 2) / np.sum(w[s0] * xm[s0] ** 2)),
                           share_pct=100 * float(np.sum(w[s1] * (vbar[s1] - vend[s1]) * xm[s1])
                                                 / den),
                           trap_subset_pct=100 * (slope0(vbar[s1], xm[s1], w[s1])
                                                  / slope0(vend[s1], xm[s1], w[s1]) - 1)
                           if s1.sum() > 3 else None,
                           truth_subset_pct=100 * (slope0(vbar[s1], xm[s1], w[s1])
                                                   / slope0(np.r_[A["t_v0"][s1], A["t_v1"][s1]],
                                                            np.r_[A["t_kap0"][s1], A["t_kap1"][s1]],
                                                            np.r_[w[s1], w[s1]]) - 1)
                           if s1.sum() > 3 else None))
    out["trap_by_rel_change"] = tr
    return out


# ---------------------------------------------------------------------- curvature model
def _bins(v, edges):
    return np.clip(np.searchsorted(edges, v, side="right") - 1, 0, len(edges) - 2)


def curvature_localize(A, w, r, S, h, wall=False) -> dict:
    """At the rc_hom optimum m_c = sum om y k^ / sum om k^2 (om = w (1 - resp)), so
    m_H / m_Hom - 1 = sum_r om k^ (y - m_Hom k^) / (m_Hom sum om k^2): an exact additive
    split over rows, m_Hom the same-weight slope of y on truth curvature."""
    y, kt, kh = A["y_piece"], A["x_true"], r.kappa
    om = w * (1 - np.nan_to_num(r.resp, nan=1.0))
    ok = np.isfinite(y) & np.isfinite(kt) & np.isfinite(kh) & (om > 0) & (A["cls"] >= 0)
    c = A["cls"]
    k = A["k"].astype(int)
    # subsets
    size = A["size"]
    Rh = 1.0 / np.maximum(np.abs(kt), 1e-12) / h
    vi = np.array([S[kk - 1]["vol"].get(int(i), np.nan) for kk, i in zip(k, A["i"])])
    vj = np.array([S[kk - 1]["vol"].get(int(j), np.nan) for kk, j in zip(k, A["j"])])
    normal = np.sign(kt) == np.sign(vi - vj)   # D-N23: kappa > 0 moves the face so i grows
    agree = np.sign(kh) == np.sign(kt)
    Rhh = 1.0 / np.maximum(np.abs(kh), 1e-12) / h
    normal_h = np.sign(kh) == np.sign(vi - vj)
    # observable splits (functions of the measurement): E[kt | k^] = k^ if the calibration
    # holds, so b_S = 1 is the test; truth-conditioned splits regress to the mean (b < 1 for
    # small |kt|, b > 1 for large) and are shown for comparison only
    groups = {
        "size A/h^2": (_bins(size, np.array([0, 16, 64, 256, np.inf])),
                       ["<16", "16-64", "64-256", ">=256"]),
        "R/h (estimated k^)": (_bins(Rhh, np.array([0, 3, 6, 12, np.inf])),
                               ["<3", "3-6", "6-12", ">=12"]),
        "sign of k^ (larger grain grows)": (np.where(normal_h, 0, 1), ["yes", "no"]),
        "R/h (truth; truth-conditioned)": (_bins(Rh, np.array([0, 3, 6, 12, np.inf])),
                                           ["<3", "3-6", "6-12", ">=12"]),
        "sign of k^ agrees with truth (truth-conditioned)": (np.where(agree, 0, 1),
                                                             ["yes", "no"]),
    }
    _ = normal
    if wall:
        ext0 = [S[kk - 1]["ext"] for kk in range(1, len(S))]
        isw = np.array([(int(i) in ext0[kk - 1]) or (int(j) in ext0[kk - 1])
                        for kk, i, j in zip(k, A["i"], A["j"])])
        groups["wall adjacent (state at interval start)"] = (np.where(isw, 0, 1), ["yes", "no"])
    rows = []
    summ = {}
    nP = len(np.unique(A["placement"]))
    for cl in range(3):
        s = ok & (c == cl)
        mH = slope0(y[s], kh[s], om[s])
        mHom = slope0(y[s], kt[s], om[s])
        mHw = slope0(y[s], kt[s], w[s])
        den = np.sum(om[s] * kh[s] ** 2)
        contrib = np.where(s, om * kh * (y - mHom * kh) / (mHom * den), 0.0)
        calib = np.where(s, om * kh * (kt - kh) / den, 0.0)
        summ[cl] = dict(m_H=mH, m_H_fit=float(r.m[cl]), m_Hom=mHom, m_Hw=mHw,
                        substitution_pct=100 * (mH / mHom - 1),
                        weighting_pct=100 * (mHom / mHw - 1),
                        calib_pct=100 * float(calib.sum()),
                        bg_weight_frac=float(1 - om[s].sum() / w[s].sum()))
        for gname, (lab, labels) in groups.items():
            for q, nm in enumerate(labels):
                ss = s & (lab == q)
                if ss.sum() < 3:
                    rows.append(dict(cls=NAMES_[cl], group=gname, subset=nm,
                                     rows_per_placement=float(ss.sum() / nP)))
                    continue
                rows.append(dict(
                    cls=NAMES_[cl], group=gname, subset=nm,
                    rows_per_placement=float(ss.sum() / nP),
                    frac_k2=float(np.sum(om[ss] * kh[ss] ** 2) / den),
                    share_pct=100 * float(contrib[ss].sum()),
                    calib_share_pct=100 * float(calib[ss].sum()),
                    b_subset=float(np.sum(om[ss] * kt[ss] * kh[ss]) / np.sum(om[ss] * kh[ss] ** 2)),
                    ratio_subset_pct=100 * (slope0(y[ss], kh[ss], om[ss])
                                            / slope0(y[ss], kt[ss], om[ss]) - 1),
                    kh_over_kt_rms=float(np.sqrt(np.sum(om[ss] * kh[ss] ** 2)
                                                 / np.sum(om[ss] * kt[ss] ** 2)))))
    return dict(summary=summ, rows=rows)


NAMES_ = ("twin", "low_angle", "general")
