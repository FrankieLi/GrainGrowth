"""D6 step 4: score T2 once with the frozen design (clauses b, c, d; clause a is in design_d6).

Inputs: runs/d6/t2_p{seed}.pkl (placements of runs/d6/placements_used.json),
runs/d6/t2_truth.pkl, scripts/boundary_motion/d6/frozen_config.json.
- Per grain and interval (population of the frozen config): estimated effective M gamma
  (trapezoid form, calibrated selected L and E) against the same grain's truth MS fit
  (truth operator on the fine labels, the state's grain volumes); clause (b) on the rows
  passing the D rule: median and area-weighted RMS of the relative error.
- Interval form against the instantaneous form on truth (T2 volume rates at both states).
- Clause (c): composition regression of the grain rates (Huber NNLS); the same regression
  on truth inputs beside; per interval beside.
- Clause (d): vanishing grains with bracketed timing; truth = instantaneous rate at k-1.
- Pre-registered companions (other candidates of the frozen set) beside, not graded.
Bootstrap over grain ids (all placements and intervals of a grain together).
Outputs: docs/boundary_motion/results/d6_t2_grains.csv, d6_t2_fits.csv, d6_t2_vanish.csv,
d6_t2_companions.csv, d6_t2_summary.json.

    uv run --group dev python -W ignore scripts/boundary_motion/d6/analyse_d6.py
"""
from __future__ import annotations

import argparse
import csv
import json
import pickle
from pathlib import Path

import numpy as np

from ggm.motion import d6
from ggm.motion.m1 import survival as SV

HERE = Path(__file__).resolve().parent
RES = Path(__import__("os").environ.get("D6_RES", "docs/boundary_motion/results"))
K_UNIT = 1e6                     # mm^2/min -> um^2/min
NCLS = 3


def req(V):
    return (3 * np.asarray(V, float) / (4 * np.pi)) ** (1 / 3)


def state_tables(rec, cfg, Lc=None, Ec=None):
    """Per grain of a measured state: V, D (calibrated), area, wall, class areas."""
    Lc = Lc or cfg["L"]["candidate"]
    Ec = Ec or cfg["E"]["candidate"]
    sL = cfg["companion_scales"]["L"][Lc]
    sE = cfg["companion_scales"]["E"][Ec]
    n = len(rec["grain_id"])
    mL = rec.get("mL", np.full(n, np.nan))
    mE = rec.get("mE", np.full(n, np.nan))
    L = np.array([d6.L_candidates({s: rec["w"][s][q] for s in rec["w"]}, mL[q])[Lc]
                  for q in range(n)])
    E = np.array([d6.E_candidates({c: rec["E"][c][q] for c in rec["E"]}, mE[q])[Ec]
                  for q in range(n)])
    D = d6.ms_driving(L / sL, E / sE)
    comp = {}
    for (a, b), A, c in zip(rec["face_pair"], rec["face_area"], rec["face_cls"]):
        for g in (int(a), int(b)):
            comp.setdefault(g, np.zeros(NCLS))
            if 0 <= c < NCLS:
                comp[g][c] += A
    return {int(g): dict(V=rec["V"][q], D=D[q], area=rec["area"][q], wall=bool(rec["wall"][q]),
                         comp=comp.get(int(g), np.zeros(NCLS)))
            for q, g in enumerate(rec["grain_id"])}


def truth_tables(tr):
    D = d6.ms_driving(tr["two_pi_L"], tr["E"])
    return {int(g): dict(V=tr["V"][q], D=D[q], rate=tr["rate"][q], area=tr["area"][q],
                         comp=tr["comp"][q], mg=tr["mg_assigned"][q])
            for q, g in enumerate(tr["grain_id"]) if np.isfinite(tr["V"][q])}


def frac(c):
    s = c.sum()
    return c / s if s > 0 else np.full(NCLS, np.nan)


def build_rows(meas, truth, cfg, h, Lc=None, Ec=None):
    rows, vanish = [], []
    rmin = cfg["population"]["r_min_h"] * h
    Dmin = cfg["population"]["clause_b_D_min"]
    tt = [truth_tables(t) for t in truth]
    times = [t["time"] for t in truth]
    for m in meas:
        st = [state_tables(r, cfg, Lc, Ec) for r in m["states"]]
        for k in range(1, len(st)):
            dt = times[k] - times[k - 1]
            A, B, TA, TB = st[k - 1], st[k], tt[k - 1], tt[k]
            for g, a in A.items():
                if g in B:
                    b = B[g]
                    if a["wall"] or b["wall"] or g not in TA or g not in TB:
                        continue
                    ra, rb = req(a["V"]), req(b["V"])
                    if min(ra, rb) < rmin:
                        continue
                    ta, tb = TA[g], TB[g]
                    Dtr = 0.5 * (a["D"] + b["D"])
                    Dtt = 0.5 * (ta["D"] + tb["D"])
                    R = 0.5 * (ra + rb)
                    k_est = d6.interval_k(a["V"], b["V"], a["D"], b["D"], dt)
                    k_tru = d6.interval_k(ta["V"], tb["V"], ta["D"], tb["D"], dt)
                    with np.errstate(divide="ignore", invalid="ignore"):
                        k_inst = 0.5 * (-ta["rate"] / ta["D"] - tb["rate"] / tb["D"])
                    rows.append(dict(
                        seed=m["seed"], k=k, grain=g, R_um=R * 1e3, dt=dt,
                        V0=a["V"], V1=b["V"], D0=a["D"], D1=b["D"], S=0.5 * (a["area"]
                                                                           + b["area"]),
                        Vt0=ta["V"], Vt1=tb["V"], Dt0=ta["D"], Dt1=tb["D"],
                        St=0.5 * (ta["area"] + tb["area"]),
                        k_est=k_est * K_UNIT, k_true=k_tru * K_UNIT, k_inst=k_inst * K_UNIT,
                        mg_assigned=0.5 * (ta["mg"] + tb["mg"]) * K_UNIT,
                        D_ok=bool(abs(Dtr) >= Dmin * 8 * np.pi * R
                                  and abs(Dtt) >= Dmin * 8 * np.pi * R),
                        f=0.5 * (frac(a["comp"]) + frac(b["comp"])),
                        ft=0.5 * (frac(ta["comp"]) + frac(tb["comp"]))))
                elif not a["wall"] and Lc is None and Ec is None:
                    s_prev, dt_prev = np.nan, np.nan
                    if k >= 2 and g in st[k - 2]:
                        s_prev = st[k - 2][g]["V"] ** (2 / 3)
                        dt_prev = times[k - 1] - times[k - 2]
                    t_ext, ok = SV.bracket_life(s_prev, a["V"] ** (2 / 3), dt_prev, dt)
                    ta = TA.get(g)
                    t_or = np.nan
                    for e in truth[k]["events"]:
                        if int(e["grain"]) == g and times[k - 1] < e["time"] <= times[k]:
                            t_or = e["time"] - times[k - 1]
                    vanish.append(dict(
                        seed=m["seed"], k=k, grain=g, R_um=req(a["V"]) * 1e3, V0=a["V"],
                        D0=a["D"], extrapolated=bool(ok),
                        k_ext=d6.vanish_k(a["V"], a["D"], t_ext) * K_UNIT,
                        k_mid=d6.vanish_k(a["V"], a["D"], 0.5 * dt) * K_UNIT,
                        k_lo=d6.vanish_k(a["V"], a["D"], dt) * K_UNIT,
                        k_true=(-ta["rate"] / ta["D"] * K_UNIT) if ta else np.nan,
                        k_oracle=(d6.vanish_k(ta["V"], ta["D"], t_or) * K_UNIT) if ta
                        else np.nan,
                        t_ext=float(t_ext), t_oracle=t_or, dt=dt))
    return rows, vanish


def clause_b_stats(rows):
    e = np.array([r["k_est"] / r["k_true"] - 1 for r in rows])
    w = np.array([r["S"] for r in rows])
    ok = np.isfinite(e)
    e, w = e[ok], w[ok]
    if not len(e):
        return dict(n=0, median=np.nan, rms=np.nan, mean=np.nan)
    return dict(n=int(len(e)), median=float(np.median(e)),
                rms=float(np.sqrt(np.sum(w * e ** 2) / np.sum(w))),
                mean=float(np.average(e, weights=w)),
                within15=float(np.mean(np.abs(e) <= 0.15)))


def boot(rows, fn, draws, seed):
    rng = np.random.default_rng(seed)
    gids = np.array(sorted({r["grain"] for r in rows}))
    by = {}
    for r in rows:
        by.setdefault(r["grain"], []).append(r)
    out = []
    for _ in range(draws):
        pick = rng.choice(gids, len(gids), replace=True)
        rr = [r for g in pick for r in by[g]]
        out.append(fn(rr))
    return out


def fit_rows(rows, truth=False):
    if len(rows) < NCLS:
        return np.full(NCLS, np.nan)
    if truth:
        y = np.array([-(r["Vt1"] - r["Vt0"]) / r["dt"] for r in rows])
        D = np.array([0.5 * (r["Dt0"] + r["Dt1"]) for r in rows])
        F = np.array([r["ft"] for r in rows])
        S = np.array([r["St"] for r in rows])
    else:
        y = np.array([-(r["V1"] - r["V0"]) / r["dt"] for r in rows])
        D = np.array([0.5 * (r["D0"] + r["D1"]) for r in rows])
        F = np.array([r["f"] for r in rows])
        S = np.array([r["S"] for r in rows])
    ok = np.isfinite(y) & np.isfinite(D) & np.isfinite(F).all(1) & (S > 0)
    return d6.composition_fit(y[ok], D[ok], F[ok], S[ok]) * K_UNIT


def write_csv(path, rows):
    if not rows:
        return
    keys = [k for k in rows[0] if not isinstance(rows[0][k], np.ndarray)]
    with open(path, "w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=keys)
        wr.writeheader()
        for r in rows:
            wr.writerow({k: (f"{r[k]:.6g}" if isinstance(r[k], (float, np.floating)) else r[k])
                         for k in keys})


def pct(x, ref):
    return 100 * (x / ref - 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(HERE / "frozen_config.json"))
    ap.add_argument("--runs", default="runs/d6")
    args = ap.parse_args()
    cfg = json.loads(Path(args.config).read_text())
    runs = Path(args.runs)
    used = json.loads((runs / "placements_used.json").read_text())["used"]
    meas = [pickle.loads((runs / f"t2_p{s}.pkl").read_bytes()) for s in used]
    truth = pickle.loads((runs / "t2_truth.pkl").read_bytes())
    h = meas[0]["h"]
    B = cfg["bootstrap"]
    rows, vanish = build_rows(meas, truth, cfg, h)
    brows = [r for r in rows if r["D_ok"]]
    # ---- clause b
    sb = clause_b_stats(brows)
    bb = boot(brows, clause_b_stats, B["draws"], B["seed"])
    for key in ("median", "rms"):
        sb[key + "_ci"] = [float(np.nanpercentile([x[key] for x in bb], q)) for q in (2.5, 97.5)]
    sb["passed"] = bool(sb["n"] > 0 and abs(sb["median"]) <= cfg["clause_b"]["tol"]
                        and sb["rms"] <= cfg["clause_b"]["tol"])
    sb_all = clause_b_stats(rows)
    per_int = {k: clause_b_stats([r for r in brows if r["k"] == k]) for k in (1, 2, 3, 4)}
    # truth: interval form vs instantaneous form, vs assigned mix
    def ratio_stats(num, den, rr):
        x = np.array([r[num] / r[den] - 1 for r in rr])
        x = x[np.isfinite(x)]
        if not len(x):
            return dict(n=0, median=np.nan, iqr=[np.nan, np.nan])
        return dict(n=int(len(x)), median=float(np.median(x)),
                    iqr=[float(np.percentile(x, 25)), float(np.percentile(x, 75))])
    inst = dict(interval_vs_instant=ratio_stats("k_true", "k_inst", brows),
                interval_vs_assigned=ratio_stats("k_true", "mg_assigned", brows),
                instant_vs_assigned=ratio_stats("k_inst", "mg_assigned", brows),
                estimate_vs_assigned=ratio_stats("k_est", "mg_assigned", brows),
                estimate_vs_instant=ratio_stats("k_est", "k_inst", brows))
    # ---- clause c
    m = fit_rows(rows)
    mt = fit_rows(rows, truth=True)
    bc = boot(rows, fit_rows, B["draws"], B["seed"] + 1)
    bct = boot(rows, lambda rr: fit_rows(rr, True), B["draws"], B["seed"] + 2)
    bc, bct = np.array(bc), np.array(bct)
    ci = lambda a: [[float(np.percentile(a[:, c], q)) for q in (2.5, 97.5)] for c in
                    range(a.shape[1])]
    rat = np.array([m[0] / m[2], m[1] / m[2]])
    brat = np.c_[bc[:, 0] / bc[:, 2], bc[:, 1] / bc[:, 2]]
    cc = cfg["clause_c"]
    ratio_err = [pct(rat[0], cc["assigned"][0]), pct(rat[1], cc["assigned"][1])]
    abs_err = [pct(m[c], cc["t2_truth_fit"][c]) for c in range(3)]
    sc = dict(m=m.tolist(), m_ci=ci(bc), ratios=rat.tolist(), ratios_ci=ci(brat),
              ratio_err_pct=ratio_err, abs_err_vs_t2_truth_fit_pct=abs_err,
              truth_composition_fit=mt.tolist(), truth_composition_ci=ci(bct),
              truth_composition_ratios=[mt[0] / mt[2], mt[1] / mt[2]],
              abs_err_vs_truth_composition_pct=[pct(m[c], mt[c]) for c in range(3)],
              n_rows=len(rows), n_grains=len({r["grain"] for r in rows}),
              area_share=[float(np.nanmean([r["f"][c] for r in rows])) for c in range(3)],
              passed=bool(all(abs(x) <= 100 * cc["ratio_tol"] for x in ratio_err)
                          and all(abs(x) <= 100 * cc["abs_tol"] for x in abs_err)))
    sc["per_interval"] = {k: fit_rows([r for r in rows if r["k"] == k]).tolist()
                          for k in (1, 2, 3, 4)}
    sc["count_rows_no_D_rule_fit_only_Dok"] = fit_rows(brows).tolist()
    # ---- clause d
    vrows = [v for v in vanish if v["D0"] > 0]
    sd = {}
    edges = [0, 2, 3, 5, 99]
    for lo, hi in zip(edges[:-1], edges[1:]):
        vv = [v for v in vrows if lo * h * 1e3 <= v["R_um"] < hi * h * 1e3
              and np.isfinite(v["k_true"]) and v["k_true"] > 0]
        if not vv:
            continue
        d = dict(n=len(vv))
        for key in ("k_ext", "k_mid", "k_lo", "k_oracle"):
            d[key + "_median_err_pct"] = float(np.nanmedian(
                [100 * (v[key] / v["k_true"] - 1) for v in vv]))
        d["frac_truth_above_lower_bound"] = float(np.mean([v["k_true"] >= v["k_lo"]
                                                           for v in vv]))
        d["life_ext_over_oracle_median"] = float(np.nanmedian([v["t_ext"] / v["t_oracle"]
                                                               for v in vv]))
        sd[f"R_{lo}h_{hi}h"] = d
    sd["n_vanishing"] = len(vanish)
    sd["n_D_positive"] = len(vrows)
    # ---- companions (other frozen candidates), not graded
    comp_rows = []
    for Lc in cfg["candidates"]["L"]:
        for Ec in cfg["candidates"]["E"]:
            if (Lc == "mesh" or Ec == "mesh") and not cfg["measure_mesh"]:
                continue
            rr, _ = build_rows(meas, truth, cfg, h, Lc, Ec)
            st = clause_b_stats([r for r in rr if r["D_ok"]])
            mm = fit_rows(rr)
            comp_rows.append(dict(L=Lc, E=Ec, n_b=st["n"], median_b=st["median"],
                                  rms_b=st["rms"], m_twin=mm[0], m_low=mm[1], m_gen=mm[2],
                                  ratio_twin=mm[0] / mm[2], ratio_low=mm[1] / mm[2]))
    RES.mkdir(parents=True, exist_ok=True)
    write_csv(RES / "d6_t2_grains.csv", [dict(r, f_twin=r["f"][0], f_low=r["f"][1],
                                              f_gen=r["f"][2]) for r in rows])
    write_csv(RES / "d6_t2_vanish.csv", vanish)
    write_csv(RES / "d6_t2_companions.csv", comp_rows)
    fits = [dict(arm="assigned", twin=0.45, low_angle=0.60, general=1.0),
            dict(arm="T2 read-back truth fit", twin=0.485, low_angle=0.652, general=1.101),
            dict(arm="M1c matched-row truth", twin=0.402, low_angle=0.564, general=0.921),
            dict(arm="M1c headline", twin=0.376, low_angle=0.573, general=0.998),
            dict(arm="D6 truth composition fit", twin=mt[0], low_angle=mt[1], general=mt[2]),
            dict(arm="D6 headline (composition fit)", twin=m[0], low_angle=m[1], general=m[2])]
    for k, v in sc["per_interval"].items():
        fits.append(dict(arm=f"D6 headline, interval {k}", twin=v[0], low_angle=v[1],
                         general=v[2]))
    write_csv(RES / "d6_t2_fits.csv", fits)
    summary = dict(placements=used, clause_b=sb, clause_b_no_D_rule=sb_all,
                   clause_b_per_interval=per_int, n_rows=len(rows), n_rows_D_ok=len(brows),
                   n_grains_D_ok=len({r["grain"] for r in brows}), interval_form=inst,
                   clause_c=sc, clause_d=sd)
    (RES / "d6_t2_summary.json").write_text(json.dumps(summary, indent=1, default=float)
                                            + "\n")
    print(json.dumps(summary, indent=1, default=float))
    for r in comp_rows:
        print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()})


if __name__ == "__main__":
    main()
