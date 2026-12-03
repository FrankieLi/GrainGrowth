"""M1b step 4: class mobility recovery on T2 aniso with the frozen design (PLAN M1b, clauses
a-f). Every design number comes from scripts/boundary_motion/m1b/frozen_config.json, fixed on
the exact beds before T2 was measured (calib_analyse_m1b.py).

Rows (as M1): face intervals present in both measured states (survivors) where both
displacement arms give a value; placements of the config pooled with weight 1 / placements.
- Indicators per state: rim identity (reference), D3 off r 1.5 h and 2 h, mesh taubin
  interior; each valid value divided by its calibrated scale (rim: per q bin; others: per size
  bin); the row value is the mean of the valid values at k - 1 and k. A row carries a usable
  curvature when at least one indicator is valid (clause c).
- Noise multiplier per indicator g = (A / A0)^(-2 p), A the rim mesh area (size of the face).
- Velocity: headline mesh lap ray with the piece rule; D1 l1local and the 3 h cap as checks.
- Fit: mixture + background with one-factor EIV on the four indicators (rim loading fixed at 1,
  others free), area weights. Bootstrap over the grains of the fitted rows, the same draws for
  every arm; draws whose fit is not ok are refitted from the default start, then dropped.
- References: matched-row truth (truth displacement / dt against the mean truth curvature of
  the two states, same rows and weights); T2 read-back truth fit (states 0-4); assigned.
- (d) 5% of the rows of each placement get a uniform random velocity in +-3 p99 |y|.
- (e) survival terms on short-lived faces (config `survival`), against the truth on the same
  faces.
- (f) displacement arms against truth displacement only.

    uv run --group dev python -W ignore scripts/boundary_motion/m1b/analyse_m1b.py
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import pickle
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from ggm.motion.groundtruth import load_state
from ggm.motion.m1.eiv import fit_eiv, ols_origin
from ggm.motion.m1.fit import grain_weights
from ggm.motion.m1.rows import classifier, face_rows, grain_rows, to_arrays, vanish_rows

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
NAMES = ("twin", "low_angle", "general")
INDS = ("rim_raw", "d3_15", "d3_20", "taubin")
UM = 1e-3


# ---------------------------------------------------------------------- indicators
def _bin(v, edges, n):
    return np.clip(np.searchsorted(np.asarray(edges), v, side="right") - 1, 0, n - 1)


def state_value(D, ind, sfx, cfg, h_um):
    """Scale-corrected indicator at one state (NaN where not valid)."""
    ci, va = cfg["indicators"][ind], cfg["validity"]
    A_h2 = D[f"rimA_raw{sfx}"] / h_um ** 2
    if ind == "rim_raw":
        x = D[f"rim_raw{sfx}"]
        ok = np.isfinite(x) & (D[f"rimq_raw{sfx}"] >= va["rim_q_min"]) \
            & (A_h2 >= va["rim_area_min_h2"])
        bv = D[f"rimq_raw{sfx}"]
    elif ind in ("d3_15", "d3_20"):
        x = D[f"{ind}{sfx}"]
        ok = np.isfinite(x) & (D[f"n{ind[3:]}{sfx}"] >= va["d3_nvalid_min"])
        bv = np.where(np.isfinite(A_h2), A_h2, D["area_d1"] / h_um ** 2)
    else:
        x = D[f"taubin{sfx}"]
        ok = np.isfinite(x) & (D[f"tnin{sfx}"] >= va["taubin_nin_min"])
        bv = np.where(np.isfinite(A_h2), A_h2, D["area_d1"] / h_um ** 2)
    sc = np.asarray(ci["scale"])
    s = sc[_bin(np.nan_to_num(bv, nan=1.0), ci["scale_bins"], len(sc))]
    return np.where(ok, x / s, np.nan)


def add_indicators(D, cfg, sfxs):
    h = cfg["h_um"]
    A = np.nanmean(np.stack([D[f"rimA_raw{s}"] for s in sfxs]), 0) if len(sfxs) > 1 \
        else D[f"rimA_raw{sfxs[0]}"]
    A = np.where(np.isfinite(A), A, D["area_d1"])
    A_h2 = np.maximum(A / h ** 2, 1.0)
    for ind in INDS:
        v = np.stack([state_value(D, ind, s, cfg, h) for s in sfxs])
        cnt = np.isfinite(v).sum(0)
        D[f"x_{ind}"] = np.where(cnt > 0, np.nansum(v, 0) / np.maximum(cnt, 1), np.nan)
        D[f"g_{ind}"] = (A_h2 / cfg["noise_A0_h2"]) ** (-2 * cfg["indicators"][ind]["noise_p"])
    D["usable"] = np.isfinite(np.stack([D[f"x_{k}"] for k in INDS])).any(0)
    D["A_face"] = A


# ---------------------------------------------------------------------- fitting
def run_fit(spec, D, w):
    if spec["kind"] == "ols":
        return ols_origin(D[spec["x"]], D[spec["y"]], D["cls"], w), dict(ok=True)
    X = np.stack([D[f"x_{k}"] for k in spec["inds"]], 1)
    G = np.stack([D[f"g_{k}"] for k in spec["inds"]], 1)
    fixed = np.array([k == spec["ref"] for k in spec["inds"]])
    r = fit_eiv(X, D[spec["y"]], D["cls"], w=w, g=G, fixed=fixed, outlier=spec["outlier"],
                init=spec.get("init"), maxiter=spec.get("maxiter", 4000))
    if not r.ok and spec.get("init") is not None:
        r = fit_eiv(X, D[spec["y"]], D["cls"], w=w, g=G, fixed=fixed, outlier=spec["outlier"])
    ex = dict(ok=r.ok, pi=r.pi, **{f"lam_{k}": float(v) for k, v in zip(spec["inds"], r.lam)},
              **{f"tau_{k}": float(v) for k, v in zip(spec["inds"], r.tau)})
    return (r.m if r.ok else np.full(3, np.nan)), dict(ex, _res=r)


def _boot_task(args):
    spec, D, wkey, seeds, grains = args
    out = []
    for b in seeds:
        w = D[wkey] * grain_weights(D["pair"], np.random.default_rng([77, b]), grains)
        m, ex = run_fit(spec, D, w)
        out.append((b, m, bool(ex.get("ok", True))))
    return out


def boot(pool, spec, D, n, wkey="w0"):
    grains = np.unique(D["pair"])
    sp = {k: v for k, v in spec.items()}
    chunks = [list(range(i, n, 3)) for i in range(3)]
    res = {}
    for part in pool.map(_boot_task, [(sp, D, wkey, c, grains) for c in chunks]):
        for b, m, ok in part:
            res[b] = (m, ok)
    B = np.array([res[b][0] for b in range(n)])
    return B, int(sum(not res[b][1] for b in range(n)))


def prepared(spec, D, wkey="w0"):
    """Spec with its full-data fit as the bootstrap start."""
    m, ex = run_fit(spec, D, D[wkey])
    sp = dict(spec)
    if spec["kind"] != "ols":
        sp["init"] = ex.pop("_res")
    else:
        ex.pop("_res", None)
    return sp, m, ex


def pct(B, q):
    B = B[np.isfinite(B).all(1)] if B.ndim == 2 else B[np.isfinite(B)]
    if len(B):
        return np.percentile(B, q, axis=0)
    return np.full((len(q),) + B.shape[1:], np.nan)


def summarise(name, m, B, model, ref_m, ref_B, extra=None, group="headline", nfail=0):
    rows = []
    ratio = m / m[2]
    Br = B / B[:, [2]]
    Bb = B / ref_B if ref_B is not None else None
    for c in range(3):
        lo, hi = pct(B[:, c], [2.5, 97.5])
        rlo, rhi = pct(Br[:, c], [2.5, 97.5])
        ra = model[c] / model[2]
        r = dict(group=group, arm=name, cls=NAMES[c], m_um2_per_min=float(m[c]), m_lo=lo,
                 m_hi=hi, ratio=float(ratio[c]), ratio_lo=rlo, ratio_hi=rhi, ratio_assigned=ra,
                 ratio_err=float(ratio[c] / ra - 1), ratio_err_lo=rlo / ra - 1,
                 ratio_err_hi=rhi / ra - 1,
                 m_vs_matched_truth=float(m[c] / ref_m[c] - 1) if ref_m is not None else np.nan,
                 m_vs_assigned=float(m[c] / model[c] - 1), boot_draws=len(B),
                 boot_failed=nfail)
        if Bb is not None:
            lo2, hi2 = pct(Bb[:, c], [2.5, 97.5])
            r.update(m_vs_matched_truth_lo=lo2 - 1, m_vs_matched_truth_hi=hi2 - 1)
        r.update({k: v for k, v in (extra or {}).items() if not k.startswith("_")})
        rows.append(r)
    return rows


def write_csv(path, rows):
    if not rows:
        return
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(path, "w", newline="") as fh:
        wr = csv.DictWriter(fh, keys, extrasaction="ignore")
        wr.writeheader()
        for r in rows:
            wr.writerow({k: (f"{v:.6g}" if isinstance(v, (float, np.floating)) else v)
                         for k, v in r.items()})


def truth_readback(states):
    X, Y, W, C, P = [], [], [], [], []
    for st in states:
        f = st.faces
        vf = np.array(json.loads(st.notes)["face_curvature_valid_fraction"], float)
        ok = np.isfinite(f.curvature) & (vf >= 0.2) & (f.area >= 4 * UM ** 2)
        X.append(f.curvature[ok] * UM); Y.append(f.velocity[ok] / UM)
        W.append(f.area[ok] / UM ** 2); C.append(f.cls[ok]); P.append(f.pair[ok])
    return {k: np.concatenate(v) for k, v in dict(x=X, y=Y, w=W, cls=C, pair=P).items()}


def sub(D, s):
    return {k: v[s] for k, v in D.items()}


def survival_block(cfg, V, GR, nP, pool, nbs, summary):
    """(e) survival terms on short-lived faces (config `survival`)."""
    surv_rows = []
    sv = cfg["survival"]
    GR["ok"] = (~GR["wall"].astype(bool)) & (GR["open_edges"] == 0) & (GR["t_life"] > 0)
    GR["K"] = (GR["curv"] + GR["tl_turn"] - np.pi / 3 * GR["E"]) / sv["ms_scale"]
    GR["rate"] = 1.5 * GR["vol"] / GR["t_life"]
    glut = {(p, k, g): q for q, (p, k, g) in enumerate(zip(GR["placement"], GR["k"],
                                                         GR["grain"]))}
    V["pair"] = np.c_[V["i"], V["j"]]
    V["w0"] = np.nan_to_num(np.where(np.isfinite(V["rimA_raw_0"]), V["rimA_raw_0"],
                                     V["area_d1"])) / nP
    yg, xg = np.full(len(V["k"]), np.nan), np.full(len(V["k"]), np.nan)
    for q in range(len(V["k"])):
        if V["cause"][q] != "grain_vanish":
            continue
        key = (V["placement"][q], V["k"][q], V["grain"][q])
        if key not in glut:
            continue
        gq = glut[key]
        if not GR["ok"][gq] or GR["K"][gq] <= 0:
            continue
        sgn = 1.0 if V["grain"][q] == V["j"][q] else -1.0
        yg[q] = sgn * GR["rate"][gq] / GR["area"][gq]
        xg[q] = sgn * GR["K"][gq] / GR["area"][gq]
    V["y_grain"], V["x_grain"] = yg, xg
    okt = V["t_life"] > 0
    V["y_face"] = np.where(okt, V["d_d1"] / (3 * np.where(okt, V["t_life"], 1)), np.nan)
    V["y_naive"] = V["d_d1"] / V["dt"]
    fvan = (V["cause"] == "face_vanish") & okt & (V["cls"] >= 0)
    gvan = np.isfinite(yg) & (V["cls"] >= 0)
    cases = {
        "grain term (MS), faces of vanishing grains": (gvan, "x_grain", "y_grain"),
        "truth at k-1, same faces (grain term rows)": (gvan, "t_kap0", "t_v0"),
        "face term (constant rate), calibrated rim at k-1": (fvan, "x_rim_raw", "y_face"),
        "face term (constant rate), truth kappa at k-1 (oracle)": (fvan, "t_kap0", "y_face"),
        "truth at k-1, same faces (face term rows)": (fvan & np.isfinite(V["x_rim_raw"]),
                                                      "t_kap0", "t_v0"),
        "truth at k-1, all face-term rows": (fvan, "t_kap0", "t_v0"),
        "uncensored d1 / dt, calibrated rim at k-1, face-term rows": (fvan, "x_rim_raw",
                                                                      "y_naive"),
        "uncensored d1 / dt, MS curvature, grain-term rows": (gvan, "x_grain", "y_naive"),
    }
    surv_m = {}
    for nm, (sel, xk, yk) in cases.items():
        Ds = sub(V, sel & np.isfinite(V[xk]) & np.isfinite(V[yk]))
        if len(Ds["k"]) < 3:
            continue
        sp = dict(kind="ols", x=xk, y=yk)
        m, _ = run_fit(sp, Ds, Ds["w0"])
        B, _ = boot(pool, sp, Ds, nbs)
        surv_m[nm] = (m, B, Ds)
        for c in range(3):
            lo, hi = pct(B[:, c], [2.5, 97.5])
            surv_rows.append(dict(case=nm, cls=NAMES[c],
                                  rows_per_placement=float((Ds["cls"] == c).sum() / nP),
                                  m_um2_per_min=m[c], m_lo=lo, m_hi=hi))
        print("survival", nm, np.round(m, 3), flush=True)
    # paired ratios to the truth on the same faces
    for est, tru in (("grain term (MS), faces of vanishing grains",
                      "truth at k-1, same faces (grain term rows)"),
                     ("face term (constant rate), calibrated rim at k-1",
                      "truth at k-1, same faces (face term rows)"),
                     ("uncensored d1 / dt, calibrated rim at k-1, face-term rows",
                      "truth at k-1, same faces (face term rows)"),
                     ("uncensored d1 / dt, MS curvature, grain-term rows",
                      "truth at k-1, same faces (grain term rows)")):
        if est in surv_m and tru in surv_m:
            me, Be, _ = surv_m[est]
            mt, Bt, _ = surv_m[tru]
            rr = Be / Bt
            for c in range(3):
                lo, hi = pct(rr[:, c], [2.5, 97.5])
                surv_rows.append(dict(case=f"ratio: {est} / truth", cls=NAMES[c],
                                      m_um2_per_min=me[c] / mt[c] - 1, m_lo=lo - 1,
                                      m_hi=hi - 1))
    G_ok = GR["ok"]
    summary["survival"] = dict(
        grains_vanishing_per_placement=float(len(GR["k"]) / nP),
        grains_used_per_placement=float(G_ok.sum() / nP),
        grain_rows_per_placement=float(gvan.sum() / nP),
        face_rows_per_placement=float(fvan.sum() / nP),
        ms_rate_vs_truth_rate_median=float(np.nanmedian(
            (GR["rate"] / GR["K"])[G_ok & (GR["K"] > 0)])) if G_ok.any() else np.nan)
    return surv_rows, surv_m


# ---------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--t2", default="runs/t2/aniso")
    ap.add_argument("--meas", default="runs/m1b")
    ap.add_argument("--config", default=str(HERE / "frozen_config.json"))
    ap.add_argument("--results", default=str(REPO / "docs/boundary_motion/results"))
    ap.add_argument("--boot", type=int, default=None)
    ap.add_argument("--boot-side", type=int, default=None)
    ap.add_argument("--prefix", default="m1b_t2")
    args = ap.parse_args()
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    cfg = json.loads(Path(args.config).read_text())
    nb = args.boot or cfg["bootstrap"]["draws"]
    nbs = args.boot_side or cfg["bootstrap"]["side_draws"]
    res = Path(args.results)
    res.mkdir(parents=True, exist_ok=True)
    pfx = args.prefix
    states = [load_state(Path(args.t2) / f"t2_aniso_s{k}") for k in cfg["t2_states"]]
    cls_fn = classifier(states)
    places = cfg["t2_placements"]
    nP = len(places)
    Fr, Vr, Gr = [], [], []
    for s in places:
        with open(Path(args.meas) / f"t2_p{s}.pkl", "rb") as fh:
            m = pickle.load(fh)
        for rows, acc in ((face_rows(m, states, cls_fn), Fr), (vanish_rows(m, states, cls_fn), Vr),
                          (grain_rows(m, states), Gr)):
            for r in rows:
                r["placement"] = s
            acc.extend(rows)
    F, V, GR = to_arrays(Fr), to_arrays(Vr), to_arrays(Gr)
    add_indicators(F, cfg, ("_0", "_1"))
    if V:
        add_indicators(V, cfg, ("_0",))
    pm = states[0].property_model
    model = np.array([c["M_gamma"]["mean"] / UM ** 2 for c in pm["classes"]]
                     + [pm["background"]["M_gamma"]["mean"] / UM ** 2])
    head_arm = "y_piece" if cfg["displacement"]["headline"].startswith("mesh") else "y_d1"
    F["y_piece"] = F["d_mesh_piece"] / F["dt"]
    F["y_cap3h"] = F["d_mesh_cap3h"] / F["dt"]
    F["y_none"] = F["d_mesh_none"] / F["dt"]
    F["y_d1"] = F["d_d1"] / F["dt"]
    F["y_true"] = F["t_disp"] / F["dt"]
    F["x_true"] = np.nanmean(np.stack([F["t_kap0"], F["t_kap1"]]), 0)
    F["pair"] = np.c_[F["i"], F["j"]]
    both = np.isfinite(F["y_piece"]) & np.isfinite(F["y_d1"]) & (F["cls"] >= 0)
    summary = dict(config=str(Path(args.config).name), placements=places,
                   assigned=model.tolist(), headline_arm=head_arm)
    pool = Pool(3)

    # ---- (f) displacement arms against truth (all survivor rows with both arms)
    disp_rows = []
    D0 = sub(F, both & np.isfinite(F["t_disp"]))
    D0["aw"] = D0["area_d1"]
    for nm, sel in (("all", np.ones(len(D0["k"]), bool)),
                    ("fast |d| >= 3 um", np.abs(D0["t_disp"]) >= 3.0),
                    ("fast |d| >= 3 h", np.abs(D0["t_disp"]) >= 3 * cfg["h_um"]),
                    ("wrap-around (pieces > 1)", (D0["npa"] > 1) | (D0["npb"] > 1))):
        Ds = sub(D0, sel)
        if len(Ds["k"]) < 5:
            continue
        grains = np.unique(Ds["pair"])
        for arm in ("d_mesh_piece", "d_mesh_cap3h", "d_mesh_none", "d_d1"):
            ok = np.isfinite(Ds[arm])
            x, y, w = Ds[arm][ok], Ds["t_disp"][ok], Ds["aw"][ok]
            sl = np.sum(w * x * y) / np.sum(w * y * y)
            bs = []
            for b in range(nbs):
                gw = grain_weights(Ds["pair"][ok], np.random.default_rng([77, b]), grains)
                bs.append(np.sum(gw * w * x * y) / np.sum(gw * w * y * y))
            disp_rows.append(dict(subset=nm, arm=arm[2:], rows=int(ok.sum() / nP),
                                  slope=sl, slope_lo=np.percentile(bs, 2.5),
                                  slope_hi=np.percentile(bs, 97.5),
                                  rms_um=float(np.sqrt(np.average((x - y) ** 2, weights=w))),
                                  median_abs_um=float(np.median(np.abs(x - y)))))
    write_csv(res / f"{pfx}_displacement.csv", disp_rows)

    # ---- (c) coverage
    cov = []
    for c in list(range(3)) + [None]:
        for k in sorted(set(F["k"].tolist())) + [None]:
            s = both.copy()
            if c is not None:
                s &= F["cls"] == c
            if k is not None:
                s &= F["k"] == k
            a = np.nan_to_num(F["area_d1"][s]).sum()
            su = s & F["usable"]
            r = dict(cls=NAMES[c] if c is not None else "all",
                     interval=k if k is not None else "all", face_intervals=int(s.sum() / nP),
                     usable=int(su.sum() / nP), frac_count=su.sum() / max(s.sum(), 1),
                     frac_area=np.nan_to_num(F["area_d1"][su]).sum() / max(a, 1e-30))
            for ind in INDS:
                r[f"frac_{ind}"] = (s & np.isfinite(F[f"x_{ind}"])).sum() / max(s.sum(), 1)
            cov.append(r)
    write_csv(res / f"{pfx}_coverage.csv", cov)
    summary["coverage"] = {r["cls"]: dict(count=r["frac_count"], area=r["frac_area"])
                           for r in cov if r["interval"] == "all"}

    # ---- fitted rows and weights
    A = sub(F, both & F["usable"])
    aw = A["area_d1"].copy()
    for s in places:
        q = A["placement"] == s
        aw[q] = aw[q] / np.mean(aw[q])
    A["w0"] = aw / nP
    A["wc"] = np.full(len(aw), 1.0 / nP)
    summary["rows_fitted_per_placement"] = int(len(aw) / nP)
    summary["rows_all_per_placement"] = int(both.sum() / nP)

    # ---- references
    spec_ref = dict(kind="ols", x="x_true", y="y_true")
    A_ref = A
    m_ref, _ = run_fit(spec_ref, A_ref, A_ref["w0"])
    B_ref, _ = boot(pool, spec_ref, A_ref, nb)
    m_refc, _ = run_fit(spec_ref, A_ref, A_ref["wc"])
    B_refc, _ = boot(pool, spec_ref, A_ref, nb, "wc")
    R = truth_readback(states)
    RB = dict(x=R["x"], y=R["y"], cls=R["cls"], pair=R["pair"], w0=R["w"])
    m_rb, _ = run_fit(dict(kind="ols", x="x", y="y"), RB, RB["w0"])
    fits_rows = []
    fits_rows += summarise("truth, matched rows (area weights)", m_ref, B_ref, model, m_ref,
                           B_ref, group="reference")
    fits_rows += summarise("truth, matched rows (count weights)", m_refc, B_refc, model, m_refc,
                           B_refc, group="reference")
    fits_rows += summarise("T2 read-back truth fit, states 0-4", m_rb, np.tile(m_rb, (2, 1)),
                           model, None, None, group="reference")
    summary.update(matched_truth=m_ref.tolist(), matched_truth_count=m_refc.tolist(),
                   readback_truth=m_rb.tolist())

    # ---- headline and variants
    EIV = dict(kind="eiv", inds=list(INDS), ref=cfg["reference"], outlier=True)
    specs = {
        "headline: mesh piece ray, mixture + EIV (4 indicators), area weights":
            (dict(EIV, y=head_arm), "w0", nb),
        "D1 l1local, mixture + EIV, area weights": (dict(EIV, y="y_d1"), "w0", nb),
        "mesh ray 3 h cap (M1 arm), mixture + EIV, area weights":
            (dict(EIV, y="y_cap3h"), "w0", nbs),
        "headline arm, count weights": (dict(EIV, y=head_arm), "wc", nbs),
        "headline arm, EIV, no background": (dict(EIV, y=head_arm, outlier=False), "w0", nbs),
        "headline arm, rim + D3 only (no mesh taubin)":
            (dict(EIV, inds=["rim_raw", "d3_15", "d3_20"], y=head_arm), "w0", nbs),
        "headline arm, no EIV: OLS on calibrated rim": (dict(kind="ols", x="x_rim_raw",
                                                             y=head_arm), "w0", nbs),
        "truth displacement, mixture + EIV (estimated curvature)":
            (dict(EIV, y="y_true"), "w0", nbs),
        "headline arm vs truth curvature (OLS, diagnostic)":
            (dict(kind="ols", x="x_true", y=head_arm), "w0", nbs),
    }
    fits = {}
    for name, (sp, wk, n) in specs.items():
        spp, m, ex = prepared(sp, A, wk)
        refm, refB = (m_ref, B_ref) if wk == "w0" else (m_refc, B_refc)
        B, nf = boot(pool, spp, A, n, wk)
        fits[name] = (m, B, ex, nf)
        fits_rows += summarise(name, m, B, model, refm, refB[:len(B)], ex,
                               group="headline" if name.startswith("headline:") else "variant",
                               nfail=nf)
        print(name, np.round(m, 4), {k: (round(v, 3) if isinstance(v, float) else v)
                                     for k, v in ex.items()}, "failed", nf, flush=True)
    # M1 design on the rows where D3 2 h is valid (D3 loading 1, mesh taubin free)
    sD3 = np.isfinite(A["x_d3_20"])
    A3 = sub(A, sD3)
    sp3 = dict(kind="eiv", inds=["d3_20", "taubin"], ref="d3_20", outlier=True, y=head_arm)
    spp, m, ex = prepared(sp3, A3, "w0")
    m_ref3, _ = run_fit(spec_ref, A3, A3["w0"])
    B_ref3, _ = boot(pool, spec_ref, A3, nbs)
    B, nf = boot(pool, spp, A3, nbs)
    fits_rows += summarise("M1 design (D3 2 h reference, taubin), its own in-regime rows", m, B,
                           model, m_ref3, B_ref3, dict(ex, rows=int(sD3.sum() / nP)),
                           group="variant", nfail=nf)
    head = list(specs)[0]
    m_h, B_h, ex_h, nf_h = fits[head]
    mD, BD, _, _ = fits["D1 l1local, mixture + EIV, area weights"]
    dr = (BD / BD[:, [2]]) - (B_h / B_h[:, [2]])
    summary["d1_minus_headline_ratio"] = {NAMES[c]: [float((mD / mD[2] - m_h / m_h[2])[c]),
                                                     *pct(dr[:, c], [2.5, 97.5]).tolist()]
                                          for c in range(2)}
    write_csv(res / f"{pfx}_fits.csv", fits_rows)

    # ---- (d) outliers: 5% of rows per placement
    out_rows = []
    ymax = 3 * np.nanpercentile(np.abs(A[head_arm]), 99)
    yo = A[head_arm].copy()
    hit = np.zeros(len(yo), bool)
    for s in places:
        idx = np.flatnonzero(A["placement"] == s)
        rng = np.random.default_rng([cfg["outliers"]["seed"], s])
        n_out = int(round(cfg["outliers"]["fraction_of_rows_per_placement"] * len(idx)))
        pick = rng.choice(idx, n_out, replace=False)
        yo[pick] = rng.uniform(-ymax, ymax, n_out)
        hit[pick] = True
    A["y_out"] = yo
    for nm, outl in (("with background", True), ("without background", False)):
        sp0 = dict(EIV, y=head_arm, outlier=outl)
        sp1 = dict(sp0, y="y_out")
        sp0, m0, _ = prepared(sp0, A)
        sp1, m1, ex1 = prepared(sp1, A)
        B0, f0 = boot(pool, sp0, A, nbs)
        B1, f1 = boot(pool, sp1, A, nbs)
        shift = (m1 / m1[2]) / (m0 / m0[2]) - 1
        Bs = (B1 / B1[:, [2]]) / (B0 / B0[:, [2]]) - 1
        for c in range(2):
            lo, hi = pct(Bs[:, c], [2.5, 97.5])
            out_rows.append(dict(model=nm, cls=NAMES[c], rows=int(len(yo) / nP),
                                 rows_injected=int(hit.sum() / nP),
                                 frac_injected=hit.mean(), ratio_clean=(m0 / m0[2])[c],
                                 ratio_injected=(m1 / m1[2])[c], shift=shift[c], shift_lo=lo,
                                 shift_hi=hi, pi_background=ex1.get("pi", np.nan),
                                 m_general_shift=m1[2] / m0[2] - 1, boot_failed=f0 + f1))
        print("outliers", nm, np.round(shift, 4), flush=True)
    write_csv(res / f"{pfx}_outliers.csv", out_rows)

    # ---- (e) survival
    if V and GR:
        surv_rows, surv_m = survival_block(cfg, V, GR, nP, pool, nbs, summary)
    else:
        surv_rows, surv_m = [], {}
    write_csv(res / f"{pfx}_survival.csv", surv_rows)

    # ---- per interval
    int_rows = []
    for k in sorted(set(A["k"].tolist())):
        Ak = sub(A, A["k"] == k)
        spp, m, ex = prepared(dict(EIV, y=head_arm), Ak)
        mr, _ = run_fit(spec_ref, Ak, Ak["w0"])
        Br, _ = boot(pool, spec_ref, Ak, nbs)
        B, nf = boot(pool, spp, Ak, nbs)
        int_rows += summarise(f"interval {k}", m, B, model, mr, Br,
                              dict(ex, rows=int(len(Ak["k"]) / nP)), group="per-interval",
                              nfail=nf)
        print("interval", k, np.round(m, 3), np.round(mr, 3), flush=True)
    int_rows += [dict(r, group="pooled") for r in
                 summarise("pooled", m_h, B_h, model, m_ref, B_ref, ex_h, nfail=nf_h)]
    write_csv(res / f"{pfx}_intervals.csv", int_rows)
    pool.close()

    # ---- clause summary
    hr = [r for r in fits_rows if r["group"] == "headline"]
    o = [r for r in out_rows if r["model"] == "with background"]
    gt = [r for r in surv_rows if r["case"].startswith("ratio: grain term")]
    ft = [r for r in surv_rows if r["case"].startswith("ratio: face term")]
    covall = summary["coverage"]
    summary["clauses"] = dict(
        a={r["cls"]: dict(ratio_err=r["ratio_err"], lo=r["ratio_err_lo"], hi=r["ratio_err_hi"],
                          pass_point=abs(r["ratio_err"]) <= 0.10,
                          pass_interval=max(abs(r["ratio_err_lo"]), abs(r["ratio_err_hi"]))
                          <= 0.15) for r in hr[:2]},
        b={r["cls"]: dict(err=r["m_vs_matched_truth"], lo=r.get("m_vs_matched_truth_lo"),
                          hi=r.get("m_vs_matched_truth_hi"),
                          pass_point=abs(r["m_vs_matched_truth"]) <= 0.15,
                          vs_assigned=r["m_vs_assigned"]) for r in hr},
        c=dict(all_count=covall["all"]["count"], general_area=covall["general"]["area"],
               pass_=covall["all"]["count"] >= 0.40 and covall["general"]["area"] >= 0.60),
        d={r["cls"]: dict(shift=r["shift"], lo=r["shift_lo"], hi=r["shift_hi"],
                          frac=r["frac_injected"], pass_point=abs(r["shift"]) <= 0.03)
           for r in o},
        e=dict(grain_term={r["cls"]: dict(err=r["m_um2_per_min"], lo=r["m_lo"], hi=r["m_hi"])
                           for r in gt},
               face_term={r["cls"]: dict(err=r["m_um2_per_min"], lo=r["m_lo"], hi=r["m_hi"])
                          for r in ft}),
        f=disp_rows)
    summary["headline"] = dict(m=m_h.tolist(), ratio=(m_h / m_h[2]).tolist(),
                               **{k: v for k, v in ex_h.items() if not k.startswith("_")},
                               boot_failed=nf_h)
    (res / f"{pfx}_summary.json").write_text(json.dumps(summary, indent=1, default=float)
                                            + "\n")
    with open(Path(args.meas) / "analysis.pkl", "wb") as fh:
        pickle.dump(dict(A=A, F=F, V=V, GR=GR, fits={k: (v[0], v[1]) for k, v in fits.items()},
                         surv={k: (v[0], v[1]) for k, v in surv_m.items()}, model=model,
                         m_ref=m_ref, B_ref=B_ref, m_rb=m_rb), fh)
    print(json.dumps(summary["clauses"], indent=1, default=float))


if __name__ == "__main__":
    main()
