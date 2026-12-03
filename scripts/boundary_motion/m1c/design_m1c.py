"""M1c step 2: fit-model design, piece-rule verification and the frozen T2 configuration
(PLAN M1c). Blind: only exact beds (T1v, T1g, the M1b exact-bed calibration) and truth
displacement through candidate fit models on the M1b T2 rows (placements 6, 8, 9, already
scored in M1b) with the rim indicator and the frozen noise model as the curvature input. No
estimated T2 displacement and no estimator class fit on T2 enters here; placements 11-15 are not
touched.

Writes (docs/boundary_motion/results):
- m1c_design_noise.csv: rim noise on T1v and T1g against the frozen model per size bin, and
  the error correlation between consecutive states (rho, used for the two-state row mean);
- m1c_design_fits.csv: candidate fit models fed truth displacement, against the matched-row
  truth, on T1v (one class) and on the M1b T2 rows (clause g: within 5% per class);
- m1c_design_rays.csv: the M1c piece rule on T1v and T1g (slopes against truth);
- scripts/boundary_motion/m1c/frozen_config.json (with --freeze).

Candidates (rc_het, rc_hom, eiv_size and eiv_size_fixtau were declared first; rc_het_broad,
rc_hom_broad and the 3 p99(|y|)^2 background floor were added during the design pass after
the first candidates were scored on the M1b T2 truth rows; all before the freeze):
- rc_het: rim de-attenuation (regression calibration, `rcal`) with the frozen size-dependent
  noise model, prior moments per class and size bin, then the class mixture with a robust
  background whose mode variance carries the de-attenuation uncertainty (sigma^2 + m^2 v);
- rc_hom: the same with a homoscedastic mode (sigma^2 only);
- eiv_size: the M1b mixture-EIV on the rim alone with a size-dependent latent prior
  (mu_c + a_c z, S_c exp(b_c z), z = log(A / 64 h^2)), noise level free;
- eiv_size_fixtau: the same with the noise level held at the frozen model.
Selection rule: the candidates that meet (g) on T1v and on the T2 rows; among them the
smallest largest |error| over all classes of both; none on T1v: stop before T2 (stop rule).
Reported beside (not candidates): OLS on the de-attenuated rim without background, the M1b
four-indicator EIV, plain OLS on the rim.

    uv run --group dev python -W ignore scripts/boundary_motion/m1c/design_m1c.py --freeze
"""
from __future__ import annotations

import argparse
import copy
import csv
import json
import pickle
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
sys.path.insert(0, str(HERE.parent / "m1b"))
from analyse_m1b import state_value  # noqa: E402
from calib_tables import arrays, interval_table  # noqa: E402

from ggm.motion.m1 import rcal  # noqa: E402
from ggm.motion.m1.eiv import fit_eiv, ols_origin  # noqa: E402

UM = 1e-3
H_UM = 4.0
A_BINS = [0.0, 8.0, 16.0, 32.0, 64.0, 128.0, 256.0, 1e9]
A0_H2 = 64.0
G_TOL = 0.05
CANDIDATES = ("rc_het", "rc_hom", "rc_het_broad", "rc_hom_broad", "eiv_size",
              "eiv_size_fixtau")
NAMES = ("twin", "low_angle", "general")


def write_csv(path, rows):
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(path, "w", newline="") as fh:
        wr = csv.DictWriter(fh, keys)
        wr.writeheader()
        for r in rows:
            wr.writerow({k: (f"{v:.6g}" if isinstance(v, (float, np.floating)) else v)
                         for k, v in r.items()})


def rim_cfg(cfg):
    ri = cfg["indicators"]["rim_raw"]
    return ri["noise_c_per_um"], ri["noise_p"]


# ---------------------------------------------------------------------- exact-bed rows
def _lut(pairs, *vals):
    return {(int(a), int(b)): tuple(v[q] for v in vals) for q, (a, b) in enumerate(pairs)}


def seq_state_rows(cal, cfg):
    """Per bed, placement, state and face: scale-corrected rim, its area, truth curvature."""
    rows = []
    for s in cal["seq"]:
        for k, (rec, tr) in enumerate(zip(s["meas"]["states"], s["truth"])):
            rc = rec["rim"]["raw"]
            L = _lut(rc["pair"], rc["kappa"], rc["area"], rc["q"])
            for q, p in enumerate(map(tuple, tr["pair"].tolist())):
                v = L.get(p, (np.nan,) * 3)
                rows.append(dict(bed=s["bed"], place=s["seed"], k=k, i=p[0], j=p[1],
                                 rim_raw=v[0] * UM, rimA_raw=v[1] / UM ** 2, rimq_raw=v[2],
                                 t_kap=tr["kappa"][q] * UM, t_area=tr["area"][q] / UM ** 2,
                                 t_disp=tr["disp"][q] / UM, time=tr["time"]))
    D = arrays(rows)
    D["x"] = state_value(D, "rim_raw", "", cfg, H_UM)
    return D


def noise_table(S, cfg):
    c, p = rim_cfg(cfg)
    out = []
    rhos = {}
    for bed in ("t1v", "t1g"):
        s = (S["bed"] == bed) & np.isfinite(S["x"]) & np.isfinite(S["t_kap"])
        e = S["x"] - S["t_kap"]
        A = S["rimA_raw"] / H_UM ** 2
        sd = rcal.rim_noise_sd(A, c, p)
        for a0, a1 in zip(A_BINS[:-1], A_BINS[1:]):
            q = s & (A >= a0) & (A < a1)
            if q.sum() < 4:
                continue
            out.append(dict(bed=bed, lo=a0, hi=a1, faces=int(q.sum()),
                            rms_err=float(np.sqrt(np.mean(e[q] ** 2))),
                            model_sd=float(np.sqrt(np.mean(sd[q] ** 2))),
                            ratio=float(np.sqrt(np.mean(e[q] ** 2) / np.mean(sd[q] ** 2)))))
        # consecutive-state correlation of the normalised errors
        key = {(pl, k, i, j): n for n, (pl, k, i, j) in enumerate(zip(S["place"], S["k"], S["i"],
                                                                     S["j"]))}
        z0, z1 = [], []
        z = e / sd
        for n in np.flatnonzero(s):
            m = key.get((S["place"][n], S["k"][n] + 1, S["i"][n], S["j"][n]))
            if m is not None and s[m]:
                z0.append(z[n]); z1.append(z[m])
        rho = float(np.corrcoef(z0, z1)[0, 1]) if len(z0) > 3 else np.nan
        rhos[bed] = (rho, len(z0))
        out.append(dict(bed=bed, lo="rho", hi="consecutive states", faces=len(z0),
                        rms_err=rho, model_sd=np.nan, ratio=np.nan))
    return out, rhos


N_LAW = 20      # surrogate draws (the T1v error is their mean; one draw scatters by ~2%)


def bed_rows(S, cfg, rho, bed="t1v", m_law=1.0, seed=31):
    """Exact-bed face intervals (one class): row value, noise variance, truth displacement
    (`y`) and a law-following surrogate (`y_law` = m_law x truth curvature + 25% scatter):
    T1v's velocities are imposed (driven cluster), not curvature driven, so its truth
    displacement carries no M gamma to recover."""
    c, p = rim_cfg(cfg)
    s = S["bed"] == bed
    key = {(pl, k, i, j): n for n, (pl, k, i, j) in
           enumerate(zip(S["place"], S["k"], S["i"], S["j"]))}
    R = []
    for n in np.flatnonzero(s):
        if S["k"][n] == 0:
            continue
        m = key.get((S["place"][n], S["k"][n] - 1, S["i"][n], S["j"][n]))
        if m is None:
            continue
        xs = np.array([S["x"][m], S["x"][n]])
        As = np.array([S["rimA_raw"][m], S["rimA_raw"][n]]) / H_UM ** 2
        sd = np.where(np.isfinite(xs), rcal.rim_noise_sd(np.nan_to_num(As, nan=1.0), c, p),
                      np.nan)
        R.append(dict(place=S["place"][n], k=S["k"][n],
                      x=np.nanmean(xs) if np.isfinite(xs).any() else np.nan,
                      nvar=float(rcal.row_noise_var(sd[0], sd[1], rho)),
                      size=np.nanmean(As), y=S["t_disp"][n] / (S["time"][n] - S["time"][m]),
                      x_true=0.5 * (S["t_kap"][m] + S["t_kap"][n]),
                      w=np.nanmean([S["t_area"][m], S["t_area"][n]]), cls=0,
                      g=(max(np.nanmean(As), 1.0) / A0_H2) ** (-2 * p)))
    D = arrays(R)
    ok = np.isfinite(D["x"]) & np.isfinite(D["y"]) & np.isfinite(D["x_true"])
    D = {k: v[ok] for k, v in D.items()}
    D["w"] = D["w"] / D["w"].mean()
    law = m_law * D["x_true"]
    rng = np.random.default_rng(seed)
    for q in range(N_LAW):
        D[f"y_law{q}"] = law + 0.25 * law.std() * rng.normal(size=len(law))
    return D


def t2_rows(cfg, rho, path="runs/m1b/analysis.pkl"):
    """M1b T2 rows (placements 6, 8, 9): rim row value and noise variance from the frozen
    model, truth displacement; the truth curvature only for the matched-row reference."""
    d = pickle.load(open(path, "rb"))
    A = d["A"]
    c, p = rim_cfg(cfg)
    sds = []
    for sfx in ("_0", "_1"):
        x = state_value(A, "rim_raw", sfx, cfg, H_UM)
        sds.append(np.where(np.isfinite(x), rcal.rim_noise_sd(
            np.nan_to_num(A[f"rimA_raw{sfx}"], nan=1.0) / H_UM ** 2, c, p), np.nan))
    D = dict(x=A["x_rim_raw"], nvar=rcal.row_noise_var(sds[0], sds[1], rho),
             size=A["A_face"] / H_UM ** 2, y=A["y_true"], x_true=A["x_true"], w=A["w0"],
             cls=A["cls"], g=A["g_rim_raw"], X4=np.stack([A[f"x_{k}"] for k in
                                                          ("rim_raw", "d3_15", "d3_20",
                                                           "taubin")], 1),
             G4=np.stack([A[f"g_{k}"] for k in ("rim_raw", "d3_15", "d3_20", "taubin")], 1))
    ok = np.isfinite(D["x"]) & np.isfinite(D["y"])
    return {k: v[ok] for k, v in D.items()}


# ---------------------------------------------------------------------- candidates
def fit_candidate(name, D, n_cls, tau0, ykey="y"):
    x, y, cls, w, size = D["x"], D[ykey], D["cls"], D["w"], D["size"]
    z = np.log(np.maximum(size, 1.0) / A0_H2)
    if name.startswith("rc_") and name != "rc_ols":
        vb = rcal.broad_vb(y) if name.endswith("broad") else None
        r = rcal.fit_rc(x, D["nvar"], y, cls, size, w=w, bins=A_BINS, n_cls=n_cls,
                        mode_var=name[3:6], vb_min=vb)
        return r.m, r.ok, dict(pi=r.pi)
    if name == "rc_ols":
        kap, _ = rcal.deattenuate(x, D["nvar"], cls, size, w, A_BINS, n_cls=n_cls)
        return ols_origin(kap, y, cls, w, n_cls), True, {}
    if name in ("eiv_size", "eiv_size_fixtau"):
        r = fit_eiv(x[:, None], y, cls, w=w, g=D["g"][:, None], n_cls=n_cls, outlier=True,
                    z=z, tau_fixed=[tau0] if name.endswith("fixtau") else None)
        return r.m, r.ok, dict(pi=r.pi, tau=float(r.tau[0]))
    if name == "eiv_m1b_4ind":
        r = fit_eiv(D["X4"], y, cls, w=w, g=D["G4"], n_cls=n_cls, outlier=True)
        return r.m, r.ok, dict(pi=r.pi)
    if name == "ols_rim":
        return ols_origin(x, y, cls, w, n_cls), True, {}
    raise ValueError(name)


def design_fits(beds, T2, tau0):
    """beds: {name: rows}. Sets: exact-bed truth displacement (reported), exact-bed law
    surrogate (judged), T2 rows with truth displacement (judged)."""
    rows, verdict = [], {}
    sets = []
    for b, D in beds.items():
        sets.append((f"{b} truth displacement", D, "y", 1))
        sets.append((f"{b} law surrogate", D, [f"y_law{q}" for q in range(N_LAW)], 1))
    sets.append(("t2 M1b rows", T2, "y", 3))
    def refit(D, yk, nc, f):
        if isinstance(yk, str):
            return f(yk)
        out = [f(k) for k in yk]
        return out
    refs = {nm: refit(D, yk, nc, lambda k, D=D, nc=nc: ols_origin(D["x_true"], D[k], D["cls"],
                                                                  D["w"], nc))
            for nm, D, yk, nc in sets}
    for name in CANDIDATES + ("rc_ols", "eiv_m1b_4ind", "ols_rim"):
        errs = []
        for bed, D, yk, nc in sets:
            ref = refs[bed]
            if name == "eiv_m1b_4ind" and nc == 1:
                continue
            if isinstance(yk, str):
                m, ok, ex = fit_candidate(name, D, nc, tau0, yk)
            else:       # mean relative error over the surrogate draws, expressed as m
                fs = [fit_candidate(name, D, nc, tau0, k) for k in yk]
                rel = np.mean([f[0] / r for f, r in zip(fs, ref)], 0)
                ref = np.mean(ref, 0)
                m, ok, ex = rel * ref, all(f[1] for f in fs), dict(draws=len(fs))
            for c in range(nc):
                e = float(m[c] / ref[c] - 1)
                errs.append((bed, e))
                rows.append(dict(candidate=name, role="candidate" if name in CANDIDATES
                                 else "reported beside", bed=bed,
                                 cls="all (one class)" if nc == 1 else NAMES[c],
                                 m=float(m[c]), matched_truth=float(ref[c]), err=e, ok=ok,
                                 rows=int((D["cls"] == c).sum()), **ex))
            print(name, bed, np.round(m / ref[:nc] - 1, 4), ok, flush=True)
        if name in CANDIDATES:
            t1 = [abs(e) for b, e in errs if b == "t1v law surrogate"]
            tg = [abs(e) for b, e in errs if b == "t1g law surrogate"]
            t2 = [abs(e) for b, e in errs if b == "t2 M1b rows"]
            verdict[name] = dict(g_t1v=max(t1) <= G_TOL, g_t1g=max(tg) <= G_TOL,
                                 g_t2=max(t2) <= G_TOL, max_abs_t2=max(t2),
                                 max_abs=max(t1 + tg + t2))
    return rows, verdict


# ---------------------------------------------------------------------- rays
def ray_table(beds_pkl):
    cal = pickle.load(open(beds_pkl, "rb"))
    I = arrays(interval_table(cal))
    rows = []
    for bed in ("t1v", "t1g"):
        s = (I["bed"] == bed) & np.isfinite(I["t_disp"]) & (I["t_area"] > 0)
        wrap = (I["npa"] > 1) | (I["npb"] > 1)
        one = (I["npa"] > 1) ^ (I["npb"] > 1)
        fast = np.abs(I["t_disp"]) >= 3.0
        subsets = {"all": s, "fast (|d| >= 3 um)": s & fast,
                   "wrap-around (pieces > 1)": s & wrap,
                   "single piece both sides": s & ~wrap,
                   "one side single, other several": s & one,
                   "wrap-around and fast": s & wrap & fast}
        for nm, sel in subsets.items():
            for arm in ("d1", "piece", "cap3h", "none"):
                ok = sel & np.isfinite(I[arm])
                if not ok.any():
                    continue
                x, y, w = I[arm][ok], I["t_disp"][ok], I["t_area"][ok]
                rows.append(dict(bed=bed, subset=nm, arm=arm, rows=int(ok.sum()),
                                 rows_subset=int(sel.sum()),
                                 slope=float(np.sum(w * x * y) / np.sum(w * y * y)),
                                 rms_um=float(np.sqrt(np.average((x - y) ** 2, weights=w))),
                                 max_abs_um=float(np.max(np.abs(x - y))),
                                 rejected_mean=float(np.mean(I["rej"][ok])) if arm == "piece"
                                 else np.nan))
    return rows


# ---------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--calib", default="runs/m1b/calib.pkl")
    ap.add_argument("--beds", default="runs/m1c/beds.pkl")
    ap.add_argument("--results", default=str(REPO / "docs/boundary_motion/results"))
    ap.add_argument("--freeze", action="store_true")
    args = ap.parse_args()
    res = Path(args.results)
    cfg0 = json.loads((HERE.parent / "m1b" / "frozen_config.json").read_text())
    c, p = rim_cfg(cfg0)
    tau0 = c * A0_H2 ** (-p)
    cal = pickle.load(open(args.calib, "rb"))
    S = seq_state_rows(cal, cfg0)
    noise_rows, rhos = noise_table(S, cfg0)
    write_csv(res / "m1c_design_noise.csv", noise_rows)
    rho = rhos["t1v"][0]
    print("rho", rhos, flush=True)
    beds = {"t1v": bed_rows(S, cfg0, rho, "t1v"), "t1g": bed_rows(S, cfg0, rho, "t1g")}
    for b, D in beds.items():
        print(b, "corr(truth velocity, truth curvature)",
              round(float(np.corrcoef(D["y"], D["x_true"])[0, 1]), 3), flush=True)
    T2 = t2_rows(cfg0, rho)
    fit_rows, verdict = design_fits(beds, T2, tau0)
    write_csv(res / "m1c_design_fits.csv", fit_rows)
    rays = ray_table(args.beds)
    write_csv(res / "m1c_design_rays.csv", rays)
    rsel = {(r["bed"], r["subset"], r["arm"]): r["slope"] for r in rays}
    checks = [("t1v", "fast (|d| >= 3 um)"), ("t1g", "wrap-around (pieces > 1)"),
              ("t1g", "single piece both sides"), ("t1g", "one side single, other several")]
    piece_ok = all(0.98 <= rsel.get((b, s, "piece"), np.nan) <= 1.02 for b, s in checks)
    # headline rule: the piece arm unless D1's mean |slope - 1| over the checks is smaller
    dev = {a: np.mean([abs(rsel.get((b, s, a), np.nan) - 1) for b, s in checks])
           for a in ("piece", "d1")}
    piece_head = bool(dev["piece"] <= dev["d1"])
    print("mean |slope - 1| over the checks", dev)
    passing = {k: v for k, v in verdict.items() if v["g_t1v"] and v["g_t2"]}
    print(json.dumps(verdict, indent=1), "piece rule", piece_ok)
    if not any(v["g_t1v"] for v in verdict.values()):
        print("STOP: no candidate meets (g) on T1v")
        return
    if passing:
        chosen = min(passing, key=lambda k: passing[k]["max_abs"])
    else:   # none meets (g) on the T2 rows: the smallest T2 error among those passing T1v
        ok1 = {k: v for k, v in verdict.items() if v["g_t1v"]}
        chosen = min(ok1, key=lambda k: ok1[k]["max_abs_t2"])
        print("no candidate meets (g) on the T2 rows; proceeding with", chosen)
    cfg = copy.deepcopy(cfg0)
    cfg.pop("deviation", None)
    cfg.update(
        step="M1c",
        frozen_on="exact beds (T0, T1v, T1g) and truth displacement through the candidate fit "
                  "models on the M1b T2 rows (placements 6, 8, 9), rim indicator and frozen "
                  "noise model only",
        t2_placements=[11, 12, 13], t2_spares=[14, 15],
        spare_rule="a placement whose measurement fails (exception or mesher timeout) is "
                   "replaced by the next spare in order, decided before any fit",
        reference="rim_raw",
        indicators_in_fit=["rim_raw"],
        indicators_dropped="d3_15, d3_20, taubin: measured and reported, not in the fit "
                           "(T2 reads 0.74-0.88 of truth, errors correlated; not re-calibrated)")
    cfg["noise_rim"] = dict(c_per_um=c, p=p, rho_consecutive=rho,
                            rho_source="T1v consecutive-state error correlation",
                            row_var="one valid state sd^2, two (sd0^2 + sd1^2 + 2 rho sd0 sd1)"
                                    " / 4, sd = c (A_state / h^2)^-p")
    cfg["displacement"] = dict(
        headline="mesh lap s 0.5 h, piece rule M1c (either side several pieces) + far guard "
                 "8 h" if piece_head else "D1 l1local",
        check="D1 l1local" if piece_head else "mesh lap s 0.5 h, piece rule M1c",
        piece_rule_verified=piece_ok,
        headline_rule="piece arm unless D1's mean |slope - 1| over the verification subsets "
                      "is smaller",
        mean_abs_dev={k: float(v) for k, v in dev.items()},
        far_h=8.0,
        verification={f"{b} {s}": {a: rsel.get((b, s, a)) for a in ("d1", "piece", "cap3h",
                                                                     "none")}
                      for b, s in checks})
    cfg["fit"] = dict(model=chosen, candidates=verdict, size_bins_h2=A_BINS, min_rows=40,
                      s2_floor=0.05, A0_h2=A0_H2, classes=list(NAMES),
                      weights="area (D1 l1local face area, normalised to mean 1 per "
                              "placement) times 1 / placements", outlier=True,
                      selection="meets (g) on T1v and on the M1b T2 rows; smallest largest "
                                "|error|")
    cfg["bootstrap"].update(draws=200, side_draws=100, refit_default_draws=20,
                            ok_flag="draws with ok = False are refitted from the default start; "
                                    "still failing draws are dropped and counted; the first 20 "
                                    "draws are also refitted from the default start and the "
                                    "difference reported")
    cfg["survival"] = dict(
        timing="bracket (t_k-1, t_k], never the truth time: self-similar extrapolation from the "
               "previous interval (grain V^(2/3), face A^(1/2) linear in time), clipped to "
               "[0.05 dt, dt]; midpoint dt / 2 where k - 1 = 0 or no shrinkage; midpoint for all "
               "reported beside",
        f_lo=0.05,
        vanish="observed: grain present in the measured volume at k - 1 and absent at k; face "
               "present at k - 1, absent at k, both grains present at k (face term)",
        grain_term="faces of a vanishing grain: y = s 1.5 V(k-1) / t_life / A_g, x = s K / A_g, "
                   "K = (curv + tl_turn - pi E / 3) / ms_scale from the mesh at k - 1; grains on "
                   "the wall or with open mesh edges left out",
        ms_scale=cfg0["survival"]["ms_scale"],
        face_term="faces vanishing while both grains survive: v = d1 / t_life (shrinking face, "
                  "radius linear in time, D1 time-mean area A0 / 3); x = calibrated rim at k - 1",
        estimate="per class OLS through the origin, rim area weights at k - 1; judged against "
                 "the truth v vs kappa at k - 1 on strictly paired rows (clause e)")
    cfg["judging"]["b"] = "absolute within 15% of the truth fit on matched rows"
    cfg["judging"]["e"] = "survival term within 15% of truth on short-lived faces, strictly " \
                          "paired rows"
    cfg["judging"]["g"] = "the chosen fit model fed truth displacement reproduces the matched " \
                          "truth within 5% per class (T2 scored rows)"
    print("chosen", chosen)
    if args.freeze:
        out = HERE / "frozen_config.json"
        out.write_text(json.dumps(cfg, indent=1, default=float) + "\n")
        print("wrote", out)


if __name__ == "__main__":
    main()
