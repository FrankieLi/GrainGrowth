"""M1b step 2: calibration tables on the exact beds and the frozen T2 design.

Reads runs/m1b/calib.pkl (calibrate_m1b.py); writes
- docs/boundary_motion/results/m1b_calib_scale.csv: slope of each indicator on the true face
  curvature (through the origin), relative and absolute RMS error and coverage, per bed and
  per bin of face size A / h^2 and of the projected-area ratio q;
- m1b_calib_noise.csv: absolute error per size bin after the scale correction (120-degree beds);
- m1b_calib_rays.csv: displacement slopes against truth on T1v and T1g (all, fast, wrap-around);
- m1b_calib_ms.csv: MacPherson-Srolovitz grain integral against the truth (double bubbles);
- scripts/boundary_motion/m1b/frozen_config.json (with --freeze): the design T2 runs with.

The frozen numbers are computed here by fixed rules, on the exact beds only:
- reference indicator: the rim identity on the mesher vertices (`rim_raw`), scale per q bin
  pooled over the 120-degree beds (double bubbles and T1v; the caps' 90 degree and shallow
  rims are a stress test, reported, not used: T2 junctions are near equilibrium);
- the other indicators (D3 1.5 h, D3 2 h, mesh taubin interior): scale per size bin, same beds;
  their loadings stay free in the fit (a check of the calibration);
- noise multiplier per indicator g = (A / A0)^(-2 p), p from a log-log fit of the absolute
  error per size bin (120-degree beds, at least 4 faces per bin);
- MS integral scale from the double bubbles (no wall contact).

    uv run --group dev python -W ignore scripts/boundary_motion/m1b/calib_analyse_m1b.py --freeze
"""
from __future__ import annotations

import argparse
import csv
import json
import pickle
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from calib_tables import arrays, face_table, grain_table, interval_table  # noqa: E402

REPO = Path(__file__).resolve().parents[3]
INDS = ("rim_raw", "rim_lap05p", "rim_lap1p", "d3_15", "d3_20", "taubin")
A_BINS = (0, 8, 16, 32, 64, 128, 256, 1e9)
Q_BINS = (0.0, 0.15, 0.3, 0.5, 0.8, 1.01)
CAL_BEDS = ("bubble", "t1v")
Q_MIN = 0.15
MIN_FACES = 4
FAST_UM = 3.0


def write_csv(path, rows):
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(path, "w", newline="") as fh:
        wr = csv.DictWriter(fh, keys)
        wr.writeheader()
        for r in rows:
            wr.writerow({k: (f"{v:.6g}" if isinstance(v, float) else v) for k, v in r.items()})


def valid(F, ind):
    ok = np.isfinite(F[ind])
    if ind.startswith("rim"):
        arm = ind.split("_", 1)[1]
        ok &= F[f"rimq_{arm}"] >= Q_MIN
    return ok


def slope_stats(x, t):
    if len(x) < 2 or np.sum(t * t) == 0:
        return dict(slope=np.nan, rel_rms=np.nan, abs_rms=np.nan)
    return dict(slope=float(np.sum(x * t) / np.sum(t * t)),
                rel_rms=float(np.sqrt(np.mean((x - t) ** 2) / np.mean(t ** 2))),
                abs_rms=float(np.sqrt(np.mean((x - t) ** 2))))


def scale_table(F):
    rows = []
    t = F["t_kap"]
    groups = [("bubble",), ("t1v",), ("cap",), ("t1g",), CAL_BEDS]
    for g in groups:
        sel_b = np.isin(F["bed"], g)
        for var, bins in (("A_h2", A_BINS), ("q", Q_BINS)):
            vv = F["A_h2"] if var == "A_h2" else F["rimq_raw"]
            for a0, a1 in zip(bins[:-1], bins[1:]):
                base = sel_b & (vv >= a0) & (vv < a1)
                for ind in INDS:
                    s = base & valid(F, ind)
                    st = slope_stats(F[ind][s & (t != 0)], t[s & (t != 0)])
                    fl = s & (t == 0)
                    rows.append(dict(beds="+".join(g), bin_var=var, lo=a0, hi=a1, indicator=ind,
                                     faces=int(base.sum()), with_value=int(s.sum()),
                                     coverage=float(s.sum() / max(base.sum(), 1)), **st,
                                     flat_faces=int(fl.sum()),
                                     flat_mean=float(np.mean(F[ind][fl])) if fl.any() else np.nan,
                                     flat_sd=float(np.std(F[ind][fl])) if fl.any() else np.nan))
    return rows


def binned_scale(F, ind, var, bins):
    """Pooled 120-degree-bed slope per bin; bins with fewer than MIN_FACES curved faces take
    the slope of all bins pooled."""
    sel = np.isin(F["bed"], CAL_BEDS) & valid(F, ind) & (F["t_kap"] != 0)
    vv = F["A_h2"] if var == "A_h2" else F["rimq_raw"]
    t = F["t_kap"]
    allv = slope_stats(F[ind][sel], t[sel])["slope"]
    out = []
    for a0, a1 in zip(bins[:-1], bins[1:]):
        s = sel & (vv >= a0) & (vv < a1)
        out.append(slope_stats(F[ind][s], t[s])["slope"] if s.sum() >= MIN_FACES else allv)
    return out, allv


def noise_model(F, ind, scale_var, scale_bins, scales):
    """Absolute error per size bin after the scale correction; power law fit."""
    sel = np.isin(F["bed"], CAL_BEDS) & valid(F, ind)
    vv = F["A_h2"] if scale_var == "A_h2" else F["rimq_raw"]
    sidx = np.clip(np.searchsorted(scale_bins, vv, side="right") - 1, 0, len(scales) - 1)
    xc = F[ind] / np.asarray(scales)[sidx]
    rows, la, lr = [], [], []
    for a0, a1 in zip(A_BINS[:-1], A_BINS[1:]):
        s = sel & (F["A_h2"] >= a0) & (F["A_h2"] < a1)
        if s.sum() < MIN_FACES:
            continue
        e = np.sqrt(np.mean((xc[s] - F["t_kap"][s]) ** 2))
        am = float(np.exp(np.mean(np.log(F["A_h2"][s]))))
        rows.append(dict(indicator=ind, lo=a0, hi=a1, faces=int(s.sum()), A_h2_geomean=am,
                         abs_rms_corrected=float(e)))
        la.append(np.log(am)); lr.append(np.log(e))
    p, c = np.polyfit(la, lr, 1) if len(la) >= 2 else (0.0, np.log(np.nan))
    for r in rows:
        r["power_law_p"] = float(-p)
    return rows, float(-p), float(np.exp(c))


def ray_table(I):
    rows = []
    for bed in ("t1v", "t1g"):
        s = (I["bed"] == bed) & np.isfinite(I["t_disp"]) & (I["t_area"] > 0)
        wrap = (I["npa"] > 1) | (I["npb"] > 1)
        subsets = {"all": s, "fast (|d| >= 3 um)": s & (np.abs(I["t_disp"]) >= FAST_UM),
                   "wrap-around (pieces > 1)": s & wrap, "single piece": s & ~wrap,
                   "wrap-around and fast": s & wrap & (np.abs(I["t_disp"]) >= FAST_UM)}
        for nm, sel in subsets.items():
            for arm in ("d1", "piece", "cap3h", "none"):
                ok = sel & np.isfinite(I[arm])
                if not ok.any():
                    continue
                x, y, w = I[arm][ok], I["t_disp"][ok], I["t_area"][ok]
                rows.append(dict(bed=bed, subset=nm, arm=arm, rows=int(ok.sum()),
                                 slope=float(np.sum(w * x * y) / np.sum(w * y * y)),
                                 rms_um=float(np.sqrt(np.average((x - y) ** 2, weights=w))),
                                 median_abs_um=float(np.median(np.abs(x - y))),
                                 max_abs_um=float(np.max(np.abs(x - y))),
                                 rejected_mean=float(np.mean(I["rej"][ok])) if arm == "piece"
                                 else np.nan))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--calib", default="runs/m1b/calib.pkl")
    ap.add_argument("--results", default=str(REPO / "docs/boundary_motion/results"))
    ap.add_argument("--freeze", action="store_true")
    args = ap.parse_args()
    res = Path(args.results)
    cal = pickle.load(open(args.calib, "rb"))
    F = arrays(face_table(cal))
    I = arrays(interval_table(cal))
    G = arrays(grain_table(cal))
    write_csv(res / "m1b_calib_scale.csv", scale_table(F))
    rays = ray_table(I)
    write_csv(res / "m1b_calib_rays.csv", rays)
    # MS on the double bubbles (and T1v grains off the walls, for the record)
    ms_rows = []
    for bed in ("bubble", "t1v"):
        s = (G["bed"] == bed) & ~G["wall"].astype(bool)
        if s.sum() < 2:
            continue
        for k in ("ms", "curv"):
            ms_rows.append(dict(bed=bed, quantity=k, grains=int(s.sum()),
                                **slope_stats(G[k][s], G["t_int"][s])))
    write_csv(res / "m1b_calib_ms.csv", ms_rows)
    # frozen numbers
    cfg_ind = {}
    noise_rows = []
    for ind in ("rim_raw", "d3_15", "d3_20", "taubin"):
        var, bins = ("q", Q_BINS[1:]) if ind == "rim_raw" else ("A_h2", A_BINS)
        sc, allv = binned_scale(F, ind, var, bins)
        nr, p, c = noise_model(F, ind, var, bins, sc)
        noise_rows += nr
        cfg_ind[ind] = dict(scale_var=var, scale_bins=list(map(float, bins)),
                            scale=[float(v) for v in sc], scale_pooled=float(allv),
                            noise_p=p, noise_c_per_um=c,
                            loading="fixed 1 (reference)" if ind == "rim_raw" else "free")
    write_csv(res / "m1b_calib_noise.csv", noise_rows)
    ms_bub = [r for r in ms_rows if r["bed"] == "bubble" and r["quantity"] == "ms"][0]
    rsel = {(r["bed"], r["subset"], r["arm"]): r for r in rays}
    keys = [("t1v", "fast (|d| >= 3 um)"), ("t1g", "wrap-around (pieces > 1)")]
    piece_ok = all(0.98 <= rsel[(b, s, "piece")]["slope"] <= 1.02 for b, s in keys)
    cfg = dict(
        step="M1b", frozen_on="exact beds only (T0 caps and double bubbles, T1v, T1g)",
        h_um=4.0, t2_placements=[6, 7, 8], t2_states=[0, 1, 2, 3, 4],
        indicators=cfg_ind, reference="rim_raw",
        validity=dict(rim_q_min=Q_MIN, rim_area_min_h2=1.0, d3_nvalid_min=1, taubin_nin_min=1,
                      row_value="mean of the valid, scale-corrected values at k - 1 and k"),
        noise_A0_h2=64.0,
        displacement=dict(headline="mesh lap s 0.5 h, piece rule" if piece_ok else "D1 l1local",
                          check="D1 l1local" if piece_ok else "mesh lap s 0.5 h, piece rule",
                          piece_rule_verified=piece_ok,
                          verification={f"{b} {s}": {a: rsel[(b, s, a)]["slope"]
                                                     for a in ("d1", "piece", "cap3h", "none")}
                                        for b, s in keys}),
        fit=dict(model="class mixture + background, one-factor EIV on the indicators",
                 classes=["twin", "low_angle", "general"], weights="area (D1 l1local face "
                 "area, normalised to mean 1 per placement) times 1 / placements",
                 outlier=True, maxiter=4000),
        bootstrap=dict(draws=200, side_draws=100, unit="grain", grains="grains in the fitted "
                       "rows", row_weight="(n_i + n_j) / 2", seed=77, init="full-data fit",
                       ok_flag="draws with ok = False are refitted from the default start; "
                       "still failing draws are dropped and counted"),
        outliers=dict(fraction_of_rows_per_placement=0.05, seed=2026,
                      velocity="uniform in +-3 x p99 |y| of the headline velocity"),
        survival=dict(
            grain_term="faces of a grain that vanishes in (t_k-1, t_k] (T2 grain_vanish time): "
                       "grain rate 1.5 V(k-1) / t_life (MacPherson-Srolovitz self-similar "
                       "shrinkage, V ~ (t_v - t)^1.5), curvature integral K = (curv + tl_turn - "
                       "pi E / 3) / ms_scale from the mesh at k-1; face row y = s rate / A_g, "
                       "x = s K / A_g (s = +1 when the vanishing grain is the face's j); "
                       "grains on the box wall or with open mesh edges are left out",
            ms_scale=float(ms_bub["slope"]),
            face_term="faces that vanish while both grains survive (T2 face_vanish time): "
                      "y = d1 / (3 t_life) (M1 constant rate, post hoc there, fresh here), "
                      "x = reference indicator at k-1 (scale-corrected)",
            estimate="per class OLS through the origin, face area weights (rim mesh area at "
                     "k-1); judged against the truth instantaneous v vs kappa at k-1 on the "
                     "same faces (clause e)"),
        judging=dict(a="ratios within 10% of assigned, 95% interval inside 15%",
                     b="absolute within 15% of the truth fit on matched rows",
                     c="usable curvature on >= 40% of face intervals and >= 60% of general "
                       "class area", d="5% of rows per placement as outliers move ratios <= 3%",
                     e="survival term within 15% of truth on short-lived faces",
                     f="displacement arms judged on displacement vs truth only"),
    )
    print(json.dumps(cfg, indent=1))
    if args.freeze:
        out = Path(__file__).resolve().parent / "frozen_config.json"
        out.write_text(json.dumps(cfg, indent=1) + "\n")
        print("wrote", out)


if __name__ == "__main__":
    main()
