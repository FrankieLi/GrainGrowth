"""M1c step 4: class mobility recovery on T2 aniso with the frozen design (PLAN M1c, clauses
a-g). Every design number comes from scripts/boundary_motion/m1c/frozen_config.json (design_m1c.py,
committed before T2 was measured). Run once; anything after it is post hoc.

Rows (as M1b): face intervals present in both measured states (survivors) where the headline
and the check displacement give a value; placements of runs/m1c/placements_used.json pooled
with weight 1 / placements.
- Curvature: the calibrated rim identity (M1b scale per q bin), row value the mean of the
  valid states; noise variance from the frozen model (sd = c (A / h^2)^-p per state, two-state
  mean with the T1v correlation rho). D3 and taubin are measured, not used in the fit.
- Fit (config `fit.model`): rim de-attenuation per class and size bin, then the class mixture
  with a broad background (variance floor 3 p99(|y|)^2) and a homoscedastic mode.
- References: matched-row truth (truth displacement / dt on the mean truth curvature of the
  two states, same rows and weights), T2 read-back truth fit, assigned.
- (d) 5% of the rows of each placement get a uniform random velocity in +-3 p99 |y|.
- (e) survival with bracketed vanishing times (config `survival`), strictly paired rows.
- (f) displacement arms against truth displacement only.
- (g) truth displacement through the chosen model against the matched-row truth.
Bootstrap over grains (200 draws headline and references, 100 side); draws whose fit is not ok
are refitted from the default start, then dropped and counted; the first 20 draws of the
headline are also refitted from the default start and the largest change is reported.

    uv run --group dev python -W ignore scripts/boundary_motion/m1c/analyse_m1c.py
"""
from __future__ import annotations

import argparse
import json
import os
import pickle
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
sys.path.insert(0, str(HERE.parent / "m1b"))
from analyse_m1b import (add_indicators, pct, state_value, sub, summarise,  # noqa: E402
                         truth_readback, write_csv)

from ggm.motion.groundtruth import load_state  # noqa: E402
from ggm.motion.m1 import rcal  # noqa: E402
from ggm.motion.m1 import survival as SV  # noqa: E402
from ggm.motion.m1.eiv import fit_eiv, ols_origin  # noqa: E402
from ggm.motion.m1.fit import grain_weights  # noqa: E402
from ggm.motion.m1.rows import classifier, face_rows, to_arrays, vanish_rows  # noqa: E402

NAMES = ("twin", "low_angle", "general")
INDS = ("rim_raw", "d3_15", "d3_20", "taubin")
UM = 1e-3
CFG: dict = {}


# ---------------------------------------------------------------------- rows
def add_noise(D, cfg, sfxs):
    nz = cfg["noise_rim"]
    h = cfg["h_um"]
    sds = []
    for s in sfxs:
        x = state_value(D, "rim_raw", s, cfg, h)
        A = np.nan_to_num(D[f"rimA_raw{s}"], nan=1.0) / h ** 2
        sds.append(np.where(np.isfinite(x), rcal.rim_noise_sd(A, nz["c_per_um"], nz["p"]),
                            np.nan))
    if len(sds) == 1:
        D["nvar"] = sds[0] ** 2
    else:
        D["nvar"] = rcal.row_noise_var(sds[0], sds[1], nz["rho_consecutive"])
    D["size"] = np.maximum(D["A_face"] / h ** 2, 1.0)


# ---------------------------------------------------------------------- fitting
def run_fit(spec, D, w, default_start=False):
    """Returns (m (3,), dict(ok, ...))."""
    k = spec["kind"]
    if k == "ols":
        return ols_origin(D[spec["x"]], D[spec["y"]], D["cls"], w), dict(ok=True)
    if k == "rc":
        f = spec["fitcfg"]
        init = None if default_start else spec.get("init")
        r = rcal.fit_rc(D["x_rim_raw"], D["nvar"], D[spec["y"]], D["cls"], D["size"], w=w,
                        bins=f["size_bins_h2"], min_rows=f["min_rows"],
                        s2_floor=f["s2_floor"], outlier=spec.get("outlier", True),
                        mode_var=spec.get("mode_var", "hom"), vb_min=spec.get("vb_min"),
                        init=init)
        if not r.ok and init is not None:
            r = rcal.fit_rc(D["x_rim_raw"], D["nvar"], D[spec["y"]], D["cls"], D["size"], w=w,
                            bins=f["size_bins_h2"], min_rows=f["min_rows"],
                            s2_floor=f["s2_floor"], outlier=spec.get("outlier", True),
                            mode_var=spec.get("mode_var", "hom"), vb_min=spec.get("vb_min"))
        return (r.m if r.ok else np.full(3, np.nan)), dict(ok=r.ok, pi=r.pi, _res=r)
    # eiv
    X = np.stack([D[f"x_{q}"] for q in spec["inds"]], 1)
    G = np.stack([D[f"g_{q}"] for q in spec["inds"]], 1)
    fixed = np.array([q == "rim_raw" for q in spec["inds"]])
    z = np.log(D["size"] / spec["fitcfg"]["A0_h2"]) if spec.get("size_prior") else None
    init = None if default_start else spec.get("init")
    r = fit_eiv(X, D[spec["y"]], D["cls"], w=w, g=G, fixed=fixed, outlier=True, init=init,
                z=z)
    if not r.ok and init is not None:
        r = fit_eiv(X, D[spec["y"]], D["cls"], w=w, g=G, fixed=fixed, outlier=True, z=z)
    return (r.m if r.ok else np.full(3, np.nan)), dict(ok=r.ok, pi=r.pi, _res=r)


def _boot_task(args):
    spec, D, wkey, seeds, grains, default_start = args
    out = []
    for b in seeds:
        w = D[wkey] * grain_weights(D["pair"], np.random.default_rng([77, b]), grains)
        m, ex = run_fit(spec, D, w, default_start)
        out.append((b, m, bool(ex.get("ok", True))))
    return out


def boot(pool, spec, D, n, wkey="w0", default_start=False):
    grains = np.unique(D["pair"])
    chunks = [list(range(i, n, 3)) for i in range(3)]
    res = {}
    for part in pool.map(_boot_task, [(spec, D, wkey, c, grains, default_start)
                                      for c in chunks]):
        for b, m, ok in part:
            res[b] = (m, ok)
    B = np.array([res[b][0] for b in range(n)])
    return B, int(sum(not res[b][1] for b in range(n)))


def prepared(spec, D, wkey="w0"):
    sp = dict(spec)
    sp["fitcfg"] = {k: CFG["fit"][k] for k in ("size_bins_h2", "min_rows", "s2_floor",
                                               "A0_h2")}
    if sp["kind"] == "rc" and sp.get("broad"):
        sp["vb_min"] = rcal.broad_vb(D[sp["y"]])
    m, ex = run_fit(sp, D, D[wkey])
    if sp["kind"] != "ols":
        sp["init"] = ex.pop("_res")
    return sp, m, ex


def headline_spec(cfg, y):
    model = cfg["fit"]["model"]
    if model.startswith("rc_"):
        return dict(kind="rc", y=y, mode_var=model[3:6], broad=model.endswith("broad"),
                    outlier=True)
    if model.startswith("eiv_size"):
        return dict(kind="eiv", inds=["rim_raw"], y=y, size_prior=True)
    raise ValueError(model)


# ---------------------------------------------------------------------- survival
def survival_rows(meas_by_place, states, cls_fn, cfg):
    """Observed vanishing (no truth timing): face rows of grains that vanish in (k-1, k] and
    faces that vanish while both grains survive, with bracketed lives."""
    sv = cfg["survival"]
    times = [float(s.time) for s in states]
    G, Fv = [], []
    for place, meas in meas_by_place.items():
        S = meas["states"]
        V = to_arrays(vanish_rows(meas, states, cls_fn))
        if not V:
            continue
        rimA = []
        for s in S:
            rc = s["rim"]["raw"]
            rimA.append({tuple(map(int, p)): a / UM ** 2 for p, a in zip(rc["pair"],
                                                                           rc["area"])})
        for q in range(len(V["k"])):
            k = int(V["k"][q])
            i, j = int(V["i"][q]), int(V["j"][q])
            gnow = set(S[k]["grain_id"].tolist())
            gprev = dict(zip(S[k - 1]["grain_id"].tolist(), S[k - 1]["grain_vol"].tolist()))
            van = [g for g in (i, j) if g not in gnow and g in gprev]
            dt = times[k] - times[k - 1]
            dtp = times[k - 1] - times[k - 2] if k >= 2 else np.nan
            base = dict(placement=place, k=k, i=i, j=j, cls=int(V["cls"][q]), dt=dt,
                        t_v0=V["t_v0"][q], t_kap0=V["t_kap0"][q], d_d1=V["d_d1"][q],
                        rim_raw_0=V["rim_raw_0"][q], rimq_raw_0=V["rimq_raw_0"][q],
                        rimA_raw_0=V["rimA_raw_0"][q], area_d1=V["area_d1"][q],
                        t_life_truth=V["t_life"][q])
            if van:
                g = min(van, key=lambda x: gprev[x])
                gi = S[k - 1].get("grains", {}).get(g)
                if gi is None:
                    continue
                v1 = gprev[g] / UM ** 3
                v0 = np.nan
                if k >= 2:
                    pv = dict(zip(S[k - 2]["grain_id"].tolist(), S[k - 2]["grain_vol"].tolist()))
                    v0 = pv.get(g, np.nan) / UM ** 3
                G.append(dict(base, grain=g, vol=v1, vol_prev=v0, curv=gi["curv"] / UM,
                              tl_turn=gi["tl_turn"] / UM, E=gi["E"] / UM,
                              area=gi["area"] / UM ** 2, wall=gi["wall"],
                              open_edges=gi["open_edges"], sign=1.0 if g == j else -1.0))
            elif i in gnow and j in gnow:
                a1 = rimA[k - 1].get((i, j), np.nan)
                a0 = rimA[k - 2].get((i, j), np.nan) if k >= 2 else np.nan
                Fv.append(dict(base, A_now=a1, A_prev=a0, dtp=dtp))
    G, Fv = to_arrays(G), to_arrays(Fv)
    if G:
        dtp = np.array([times[k - 1] - times[k - 2] if k >= 2 else np.nan for k in G["k"]])
        G["K"] = (G["curv"] + G["tl_turn"] - np.pi / 3 * G["E"]) / sv["ms_scale"]
        G["ok"] = (~G["wall"].astype(bool)) & (G["open_edges"] == 0) & (G["K"] > 0)
        for mode in ("extrapolate", "midpoint"):
            t, ex = SV.bracket_life(G["vol_prev"] ** (2 / 3), G["vol"] ** (2 / 3), dtp, G["dt"],
                                    mode=mode, f_lo=sv["f_lo"])
            y, x = SV.grain_term(G["vol"], G["K"], G["area"], t, G["sign"])
            G[f"y_{mode}"] = np.where(G["ok"], y, np.nan)
            G[f"x_{mode}"] = np.where(G["ok"], x, np.nan)
            G[f"tl_{mode}"] = t
            if mode == "extrapolate":
                G["extrapolated"] = ex
        G["w0"] = np.nan_to_num(np.where(np.isfinite(G["rimA_raw_0"]), G["rimA_raw_0"],
                                         G["area_d1"]))
        G["pair"] = np.c_[G["i"], G["j"]]
    if Fv:
        for mode in ("extrapolate", "midpoint"):
            t, ex = SV.bracket_life(np.sqrt(Fv["A_prev"]), np.sqrt(Fv["A_now"]), Fv["dtp"],
                                    Fv["dt"], mode=mode, f_lo=sv["f_lo"])
            Fv[f"y_{mode}"] = SV.face_term(Fv["d_d1"], t)
            Fv[f"tl_{mode}"] = t
            if mode == "extrapolate":
                Fv["extrapolated"] = ex
        Fv["x_rim"] = state_value(Fv, "rim_raw", "_0", cfg, cfg["h_um"])
        Fv["w0"] = np.nan_to_num(np.where(np.isfinite(Fv["rimA_raw_0"]), Fv["rimA_raw_0"],
                                          Fv["area_d1"]))
        Fv["pair"] = np.c_[Fv["i"], Fv["j"]]
    return G, Fv


def survival_block(pool, G, Fv, nP, nbs):
    rows, summ = [], {}
    cases = []
    if G:
        for mode in ("extrapolate", "midpoint"):
            cases.append((f"grain term (MS), {mode}", G, f"x_{mode}", f"y_{mode}"))
    if Fv:
        for mode in ("extrapolate", "midpoint"):
            cases.append((f"face term (shrinking face), {mode}", Fv, "x_rim", f"y_{mode}"))
    for nm, D, xk, yk in cases:
        s = np.isfinite(D[xk]) & np.isfinite(D[yk]) & np.isfinite(D["t_kap0"]) \
            & np.isfinite(D["t_v0"]) & (D["cls"] >= 0) & (D["w0"] > 0)
        Ds = sub(D, s)
        if len(Ds["k"]) < 5:
            continue
        spe, spt = dict(kind="ols", x=xk, y=yk), dict(kind="ols", x="t_kap0", y="t_v0")
        me, _ = run_fit(spe, Ds, Ds["w0"])
        mt, _ = run_fit(spt, Ds, Ds["w0"])
        Be, _ = boot(pool, spe, Ds, nbs)
        Bt, _ = boot(pool, spt, Ds, nbs)
        rr = Be / Bt
        for c in range(3):
            lo, hi = pct(rr[:, c], [2.5, 97.5])
            rows.append(dict(case=nm, cls=NAMES[c],
                             rows_per_placement=float((Ds["cls"] == c).sum() / nP),
                             m_est=me[c], m_truth_same_rows=mt[c], err=me[c] / mt[c] - 1,
                             err_lo=lo - 1, err_hi=hi - 1,
                             extrapolated_frac=float(np.mean(Ds["extrapolated"]))
                             if "extrapolated" in Ds else np.nan))
        summ[nm] = {NAMES[c]: float(me[c] / mt[c] - 1) for c in range(3)}
        print("survival", nm, np.round(me / mt - 1, 3), flush=True)
    return rows, summ


# ---------------------------------------------------------------------- main
def main():
    global CFG
    ap = argparse.ArgumentParser()
    ap.add_argument("--t2", default="runs/t2/aniso")
    ap.add_argument("--meas", default="runs/m1c")
    ap.add_argument("--config", default=str(HERE / "frozen_config.json"))
    ap.add_argument("--results", default=str(REPO / "docs/boundary_motion/results"))
    ap.add_argument("--prefix", default="m1c_t2")
    args = ap.parse_args()
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    cfg = CFG = json.loads(Path(args.config).read_text())
    nb, nbs = cfg["bootstrap"]["draws"], cfg["bootstrap"]["side_draws"]
    nref = cfg["bootstrap"]["refit_default_draws"]
    res = Path(args.results)
    pfx = args.prefix
    used = json.loads((Path(args.meas) / "placements_used.json").read_text())
    places = used["used"][:len(cfg["t2_placements"])]
    nP = len(places)
    states = [load_state(Path(args.t2) / f"t2_aniso_s{k}") for k in cfg["t2_states"]]
    cls_fn = classifier(states)
    Fr, meas_by_place = [], {}
    for s in places:
        with open(Path(args.meas) / f"t2_p{s}.pkl", "rb") as fh:
            m = pickle.load(fh)
        meas_by_place[s] = m
        for r in face_rows(m, states, cls_fn):
            r["placement"] = s
            Fr.append(r)
    F = to_arrays(Fr)
    add_indicators(F, cfg, ("_0", "_1"))
    add_noise(F, cfg, ("_0", "_1"))
    pm = states[0].property_model
    model = np.array([c["M_gamma"]["mean"] / UM ** 2 for c in pm["classes"]]
                     + [pm["background"]["M_gamma"]["mean"] / UM ** 2])
    head_arm = "y_piece" if cfg["displacement"]["headline"].startswith("mesh") else "y_d1"
    for a in ("piece", "cap3h", "none"):
        F[f"y_{a}"] = F[f"d_mesh_{a}"] / F["dt"]
    F["y_d1"] = F["d_d1"] / F["dt"]
    F["y_true"] = F["t_disp"] / F["dt"]
    F["x_true"] = np.nanmean(np.stack([F["t_kap0"], F["t_kap1"]]), 0)
    F["pair"] = np.c_[F["i"], F["j"]]
    F["usable"] = np.isfinite(F["x_rim_raw"]) & np.isfinite(F["nvar"])
    both = np.isfinite(F["y_piece"]) & np.isfinite(F["y_d1"]) & (F["cls"] >= 0)
    summary = dict(config=Path(args.config).name, placements=places, measured=used,
                   assigned=model.tolist(), headline_arm=head_arm, model=cfg["fit"]["model"])
    pool = Pool(3)

    # ---- (f) displacement arms against truth
    disp_rows = []
    D0 = sub(F, both & np.isfinite(F["t_disp"]))
    one = (D0["npa"] > 1) ^ (D0["npb"] > 1)
    for nm, sel in (("all", np.ones(len(D0["k"]), bool)),
                    ("fast |d| >= 3 um", np.abs(D0["t_disp"]) >= 3.0),
                    ("fast |d| >= 3 h", np.abs(D0["t_disp"]) >= 3 * cfg["h_um"]),
                    ("wrap-around (pieces > 1)", (D0["npa"] > 1) | (D0["npb"] > 1)),
                    ("one side single, other several", one),
                    ("single piece both sides", (D0["npa"] == 1) & (D0["npb"] == 1))):
        Ds = sub(D0, sel)
        if len(Ds["k"]) < 5:
            continue
        grains = np.unique(Ds["pair"])
        for arm in ("d_mesh_piece", "d_mesh_cap3h", "d_mesh_none", "d_d1"):
            ok = np.isfinite(Ds[arm])
            x, y, w = Ds[arm][ok], Ds["t_disp"][ok], Ds["area_d1"][ok]
            sl = np.sum(w * x * y) / np.sum(w * y * y)
            bs = []
            for b in range(nbs):
                gw = grain_weights(Ds["pair"][ok], np.random.default_rng([77, b]), grains)
                bs.append(np.sum(gw * w * x * y) / np.sum(gw * w * y * y))
            disp_rows.append(dict(subset=nm, arm=arm[2:], rows=int(ok.sum() / nP),
                                  slope=sl, slope_lo=np.percentile(bs, 2.5),
                                  slope_hi=np.percentile(bs, 97.5),
                                  rms_um=float(np.sqrt(np.average((x - y) ** 2, weights=w))),
                                  far_3h_rows=int(np.sum(np.abs(x - y) > 3 * cfg["h_um"]))))
    # rows the piece arm leaves without a value (guard or no match)
    summary["piece_no_value_rows_per_placement"] = float(
        np.sum(np.isfinite(F["y_d1"]) & ~np.isfinite(F["y_piece"]) & (F["cls"] >= 0)) / nP)
    write_csv(res / f"{pfx}_displacement.csv", disp_rows)
    print("displacement done", flush=True)

    # ---- (c) coverage
    cov = []
    for c in list(range(3)) + [None]:
        s = both if c is None else both & (F["cls"] == c)
        su = s & F["usable"]
        a = np.nan_to_num(F["area_d1"][s]).sum()
        cov.append(dict(cls=NAMES[c] if c is not None else "all",
                        face_intervals=int(s.sum() / nP), usable=int(su.sum() / nP),
                        frac_count=su.sum() / max(s.sum(), 1),
                        frac_area=np.nan_to_num(F["area_d1"][su]).sum() / max(a, 1e-30)))
    write_csv(res / f"{pfx}_coverage.csv", cov)
    summary["coverage"] = {r["cls"]: dict(count=r["frac_count"], area=r["frac_area"])
                           for r in cov}

    # ---- fitted rows and weights
    A = sub(F, both & F["usable"])
    aw = A["area_d1"].copy()
    for s in places:
        q = A["placement"] == s
        aw[q] = aw[q] / np.mean(aw[q])
    A["w0"] = aw / nP
    A["wc"] = np.full(len(aw), 1.0 / nP)
    summary["rows_fitted_per_placement"] = int(len(aw) / nP)

    # ---- references
    spec_ref = dict(kind="ols", x="x_true", y="y_true")
    m_ref, _ = run_fit(spec_ref, A, A["w0"])
    B_ref, _ = boot(pool, spec_ref, A, nb)
    m_refc, _ = run_fit(spec_ref, A, A["wc"])
    B_refc, _ = boot(pool, spec_ref, A, nb, "wc")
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
    print("references", np.round(m_ref, 4), np.round(m_rb, 4), flush=True)

    # ---- headline and variants
    H = headline_spec(cfg, head_arm)
    specs = {
        f"headline: {cfg['fit']['model']}, mesh piece ray M1c, area weights": (H, "w0", nb),
        "truth displacement, same model (clause g)": (dict(H, y="y_true"), "w0", nb),
        "D1 l1local, same model": (dict(H, y="y_d1"), "w0", nb),
        "mesh 3 h cap, same model": (dict(H, y="y_cap3h"), "w0", nbs),
        "headline arm, count weights": (H, "wc", nbs),
        "headline arm, no background": (dict(H, outlier=False), "w0", nbs),
        "headline arm, rc with free background (rc_hom)": (dict(H, broad=False), "w0", nbs),
        "headline arm, rc_het broad": (dict(H, mode_var="het"), "w0", nbs),
        "headline arm, EIV rim with size prior": (dict(kind="eiv", inds=["rim_raw"],
                                                       y=head_arm, size_prior=True), "w0",
                                                  nbs),
        "headline arm, M1b mixture-EIV (4 indicators)": (dict(kind="eiv", inds=list(INDS),
                                                              y=head_arm), "w0", nbs),
        "headline arm, OLS on calibrated rim (no de-attenuation)":
            (dict(kind="ols", x="x_rim_raw", y=head_arm), "w0", nbs),
        "headline arm vs truth curvature (OLS, diagnostic)":
            (dict(kind="ols", x="x_true", y=head_arm), "w0", nbs),
    }
    fits = {}
    for name, (sp, wk, n) in specs.items():
        spp, m, ex = prepared(sp, A, wk)
        refm, refB = (m_ref, B_ref) if wk == "w0" else (m_refc, B_refc)
        B, nf = boot(pool, spp, A, n, wk)
        fits[name] = (m, B, ex, nf, spp)
        fits_rows += summarise(name, m, B, model, refm, refB[:len(B)], ex,
                               group="headline" if name.startswith("headline:") else "variant",
                               nfail=nf)
        print(name, np.round(m, 4), np.round(m / refm - 1, 4), "failed", nf, flush=True)
    head = list(specs)[0]
    m_h, B_h, ex_h, nf_h, sp_h = fits[head]
    # refit the first draws from the default start (bootstrap start check)
    Bd, nfd = boot(pool, sp_h, A, nref, default_start=True)
    diff = np.nanmax(np.abs(Bd / B_h[:nref] - 1))
    summary["bootstrap_default_start_check"] = dict(draws=nref, max_rel_change=float(diff),
                                                    failed=nfd)
    write_csv(res / f"{pfx}_fits.csv", fits_rows)

    # ---- (d) outliers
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
        sp0, m0, _ = prepared(dict(H, outlier=outl), A)
        sp1, m1, ex1 = prepared(dict(H, outlier=outl, y="y_out"), A)
        B0, f0 = boot(pool, sp0, A, nbs)
        B1, f1 = boot(pool, sp1, A, nbs)
        shift = (m1 / m1[2]) / (m0 / m0[2]) - 1
        Bs = (B1 / B1[:, [2]]) / (B0 / B0[:, [2]]) - 1
        for c in range(2):
            lo, hi = pct(Bs[:, c], [2.5, 97.5])
            out_rows.append(dict(model=nm, cls=NAMES[c], rows=int(len(yo) / nP),
                                 rows_injected=int(hit.sum() / nP), frac_injected=hit.mean(),
                                 ratio_clean=(m0 / m0[2])[c], ratio_injected=(m1 / m1[2])[c],
                                 shift=shift[c], shift_lo=lo, shift_hi=hi,
                                 pi_background=ex1.get("pi", np.nan),
                                 m_general_shift=m1[2] / m0[2] - 1, boot_failed=f0 + f1))
        print("outliers", nm, np.round(shift, 4), flush=True)
    write_csv(res / f"{pfx}_outliers.csv", out_rows)

    # ---- (e) survival
    G, Fv = survival_rows(meas_by_place, states, cls_fn, cfg)
    surv_rows, surv_summ = survival_block(pool, G, Fv, nP, nbs)
    write_csv(res / f"{pfx}_survival.csv", surv_rows)
    summary["survival"] = dict(
        cases=surv_summ,
        grain_rows_per_placement=float(len(G.get("k", [])) / nP) if G else 0.0,
        grains_vanishing_per_placement=float(len({(p, g) for p, g in zip(G["placement"],
                                                                         G["grain"])}) / nP)
        if G else 0.0,
        face_rows_per_placement=float(len(Fv.get("k", [])) / nP) if Fv else 0.0,
        grain_tlife_vs_truth_median=float(np.nanmedian(G["tl_extrapolate"]
                                                       / G["t_life_truth"])) if G else np.nan,
        face_tlife_vs_truth_median=float(np.nanmedian(Fv["tl_extrapolate"]
                                                      / Fv["t_life_truth"])) if Fv else np.nan)

    # ---- per interval
    int_rows = []
    for k in sorted(set(A["k"].tolist())):
        Ak = sub(A, A["k"] == k)
        spp, m, ex = prepared(H, Ak)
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

    # ---- clauses
    hr = [r for r in fits_rows if r["group"] == "headline"]
    gr = [r for r in fits_rows if r["arm"] == "truth displacement, same model (clause g)"]
    o = [r for r in out_rows if r["model"] == "with background"]
    covall = summary["coverage"]
    ge = surv_summ.get("grain term (MS), extrapolate", {})
    fe = surv_summ.get("face term (shrinking face), extrapolate", {})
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
        e=dict(grain_term={c: dict(err=v, pass_=abs(v) <= 0.15) for c, v in ge.items()},
               face_term={c: dict(err=v, pass_=abs(v) <= 0.15) for c, v in fe.items()}),
        f=disp_rows,
        g={r["cls"]: dict(err=r["m_vs_matched_truth"], pass_=abs(r["m_vs_matched_truth"])
                          <= 0.05) for r in gr})
    summary["headline"] = dict(m=m_h.tolist(), ratio=(m_h / m_h[2]).tolist(),
                               **{k: v for k, v in ex_h.items() if not k.startswith("_")},
                               boot_failed=nf_h)
    (res / f"{pfx}_summary.json").write_text(json.dumps(summary, indent=1, default=float)
                                            + "\n")
    with open(Path(args.meas) / "analysis.pkl", "wb") as fh:
        pickle.dump(dict(A=A, F=F, G=G, Fv=Fv, fits={k: (v[0], v[1]) for k, v in fits.items()},
                         model=model, m_ref=m_ref, B_ref=B_ref, m_rb=m_rb), fh)
    print(json.dumps({k: v for k, v in summary["clauses"].items() if k != "f"}, indent=1,
                     default=float))


if __name__ == "__main__":
    main()
