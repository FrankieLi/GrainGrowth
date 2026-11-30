"""S1 analysis: paired comparisons from runs/s1 (run_s1_paired.py) and the phase-2 regime
tables from the committed results of D1, D3, D4, R1, R2 and R3 (plus the S1 paired rows).

Writes to docs/boundary_motion/results (`--results` moves them):
- s1_paired_rank.csv: per quantity, spacing and regime, every arm on the faces all of them
  cover; RMS with 95% intervals, difference from the best with its interval, verdict
- s1_paired_tests.csv: the prespecified pairwise tests (D-N88), each on the faces both arms
  cover
- s1_paired_bed.csv: per bed, spacing and arm: RMS, bias, coverage (point values)
- s1_regime_disp.csv, s1_regime_curv.csv, s1_regime_junc.csv: one row per regime and
  comparison, copied from the committed CSV named in `source` (or from s1_paired_*), with
  `paired` saying whether the two arms were scored on the same faces, seeds and lags

Bootstrap: groups (bed, seed), then rows within a group, 1000 resamples, seeded; the files are
byte-identical on rerun. Reproduce:
    uv run --group dev python -W ignore scripts/boundary_motion/s1/analyse_s1.py
"""
from __future__ import annotations

import argparse
import csv
import gzip
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[3]
RES = REPO / "docs/boundary_motion/results"
N_BOOT = 1000
CLASS = {"sphR20": "isotropic", "sphR80": "isotropic", "t1_sphere": "isotropic",
         "cylinder_shrink": "confined", "t1_tricrystal": "confined",
         "plane_translate": "plane", "t1_voronoi": "network", "t1_voronoi_driven": "network",
         "t1_four_grains": "network"}
BENDING = ("t1_voronoi_driven", "t1_four_grains")
NET_CURVED = ("t1_tricrystal", "t1_voronoi_driven", "t1_four_grains")
DISP_ARMS = ("D1-l1local", "D1-l1face", "mesh-lap-ray", "D4-ind-norm-1h",
             "D4-ind-norm-1h-nojm", "D4-ind-corr-1.5h")
CURV_ARMS = ("D3-off-r2h", "D3-off-r3h", "D4-indc-1.5h", "mesh-taubin-whole",
             "mesh-taubin-interior")
DISP_TESTS = (("mesh-lap-ray", "D1-l1local"), ("D4-ind-norm-1h", "mesh-lap-ray"),
              ("D4-ind-norm-1h", "D1-l1local"), ("D4-ind-norm-1h-nojm", "D4-ind-norm-1h"),
              ("D4-ind-norm-1h-nojm", "mesh-lap-ray"), ("D4-ind-corr-1.5h", "mesh-lap-ray"),
              ("D4-ind-corr-1.5h", "D4-ind-norm-1h"), ("D1-l1face", "mesh-lap-ray"),
              ("D1-l1face", "D1-l1local"))
CURV_TESTS = (("D4-indc-1.5h", "D3-off-r2h"), ("D3-off-r3h", "D3-off-r2h"),
              ("D4-indc-1.5h", "D3-off-r3h"), ("mesh-taubin-interior", "D3-off-r2h"),
              ("mesh-taubin-interior", "D4-indc-1.5h"),
              ("mesh-taubin-interior", "mesh-taubin-whole"),
              ("mesh-taubin-whole", "D3-off-r2h"))
FLOOR = {"um": 1e-3, "relative": 1e-4, "per_um": 1e-6}


def fmt(v):
    if isinstance(v, (float, np.floating)):
        return "" if not np.isfinite(v) else float(f"{v:.5g}")
    if isinstance(v, (np.integer,)):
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
            w.writerow({k: fmt(v) for k, v in r.items()})


def read_csv(path):
    with open(path, newline="") as fh:
        return list(csv.DictReader(fh))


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


# ---------------------------------------------------------------------- paired statistics
def rms(e, w):
    w = w / w.sum()
    return float(np.sqrt((w * e ** 2).sum()))


def boot_multi(E, w, groups, rng):
    """E (n_arms, n_rows) errors; RMS per arm with intervals, resampling groups then rows.
    Returns est (n_arms,), replicates (N_BOOT, n_arms)."""
    def st(idx):
        ww = w[idx] / w[idx].sum()
        return np.sqrt((ww * E[:, idx] ** 2).sum(1))
    est = st(np.arange(len(w)))
    reps = np.empty((N_BOOT, len(E)))
    for b in range(N_BOOT):
        pick = rng.integers(0, len(groups), len(groups))
        idx = np.concatenate([groups[p][rng.integers(0, len(groups[p]), len(groups[p]))]
                              for p in pick])
        reps[b] = st(idx)
    return est, reps


def verdict(diff, lo, hi, better, unit):
    """diff = arm - reference (positive: arm worse)."""
    thr = max(FLOOR[unit], 0.01 * better)
    if lo > 0 and diff >= thr:
        return "worse"
    if hi < 0 and -diff >= thr:
        return "better"
    return "tie"


def disp_regimes(F):
    bed = F["bed"]
    cls = np.array([CLASS[b] for b in bed])
    return {"all": np.ones(len(bed), bool), "isotropic": cls == "isotropic",
            "confined": cls == "confined", "plane": cls == "plane", "network": cls == "network",
            "network-bending": np.isin(bed, BENDING), "network-flat": bed == "t1_voronoi"}


def curv_regimes(C, h):
    bed = C["bed"]
    sc = C["scale_um"]
    curved = np.isfinite(sc)
    return {"curved": curved, "curved R/h<8": curved & (sc / h < 8),
            "curved R/h>=8": curved & (sc / h >= 8),
            "network-curved": np.isin(bed, NET_CURVED), "network-flat": bed == "t1_voronoi",
            "plane": bed == "plane_translate"}


def table_of(T, key_cols, arms):
    """Pivot face rows: {key tuple: {arm: value}} -> arrays aligned on keys."""
    keys = list(zip(*[T[c] for c in key_cols]))
    idx = {}
    for q, k in enumerate(keys):
        idx.setdefault(k, {})[T["est"][q]] = q
    ks = sorted(k for k in idx if all(a in idx[k] for a in arms))
    rows = {a: np.array([idx[k][a] for k in ks], int) for a in arms}
    return ks, rows


def paired_analysis(runs, res):
    F = read_faces(runs / "paired_disp.csv.gz")
    C = read_faces(runs / "paired_curv.csv.gz")
    rng = np.random.default_rng(88)
    rank, tests, beds = [], [], []
    for quant, T, arms, keyc, tlist in (
            ("displacement", F, DISP_ARMS, ("bed", "hkey", "seed", "k0", "i", "j"), DISP_TESTS),
            ("curvature", C, CURV_ARMS, ("bed", "hkey", "seed", "state", "i", "j"), CURV_TESTS)):
        ks, rows = table_of(T, keyc, arms)
        base = rows[arms[0]]
        S = {c: T[c][base] for c in T}                  # per-key truth columns
        if quant == "displacement":
            est = {a: T["d_est_um"][rows[a]] for a in arms}
            truth = S["d_true_um"]
            err = {a: est[a] - truth for a in arms}
            wts = S["area_um2"]
            unit_of = lambda m: np.full(m.sum(), "um")
        else:
            est = {a: T["k_est_per_um"][rows[a]] for a in arms}
            truth = S["k_true_per_um"]
            curved = np.isfinite(S["scale_um"])
            err = {a: np.where(curved, (est[a] - truth) / np.abs(truth), est[a] - truth)
                   for a in arms}
            wts = np.where(curved, 1.0, S["area_um2"])
        for hk in ("c4", "c2"):
            h = 4.0 if hk == "c4" else 2.0
            regs = disp_regimes(S) if quant == "displacement" else curv_regimes(S, h)
            for reg, m0 in regs.items():
                m = m0 & (S["hkey"] == hk)
                if not m.any():
                    continue
                unit = "um" if quant == "displacement" else (
                    "relative" if np.isfinite(S["scale_um"][m]).all() else "per_um")
                grp = np.array([f"{b}/{s:g}" for b, s in zip(S["bed"][m], S["seed"][m])])
                ug, inv = np.unique(grp, return_inverse=True)
                groups = [np.flatnonzero(inv == g) for g in range(len(ug))]
                # coverage: share of this regime's truth rows each arm covers
                cov = {}
                for a in arms:
                    ma = (T["est"] == a) & (T["hkey"] == hk)
                    ma &= np.isin(T["bed"], np.unique(S["bed"][m]))
                    v = T["d_est_um" if quant == "displacement" else "k_est_per_um"][ma]
                    cov[a] = float(np.isfinite(v).mean()) if ma.any() else np.nan
                # rank on faces every arm covers
                ok = m.copy()
                for a in arms:
                    ok &= np.isfinite(err[a])
                sub = np.flatnonzero(ok)
                if len(sub) >= 4:
                    g2 = np.array([f"{b}/{s:g}" for b, s in zip(S["bed"][sub], S["seed"][sub])])
                    ug2, inv2 = np.unique(g2, return_inverse=True)
                    groups2 = [np.flatnonzero(inv2 == g) for g in range(len(ug2))]
                    E = np.stack([err[a][sub] for a in arms])
                    e0, reps = boot_multi(E, wts[sub], groups2, rng)
                    b = int(np.argmin(e0))
                    for q, a in enumerate(arms):
                        d = reps[:, q] - reps[:, b]
                        lo, hi = np.percentile(d, [2.5, 97.5])
                        rlo, rhi = np.percentile(reps[:, q], [2.5, 97.5])
                        bias = float(np.average(E[q], weights=wts[sub]))
                        rank.append(dict(
                            quantity=quant, hkey=hk, regime=reg, unit=unit, arm=a,
                            n_rows=len(sub), n_groups=len(groups2),
                            coverage=cov[a], rms=e0[q], rms_lo=rlo, rms_hi=rhi, bias=bias,
                            best=arms[b], minus_best=e0[q] - e0[b], minus_best_lo=lo,
                            minus_best_hi=hi,
                            verdict="best" if q == b else
                            verdict(e0[q] - e0[b], lo, hi, e0[b], unit).replace(
                                "worse", "behind")))
                for a, bb in tlist:
                    okp = m & np.isfinite(err[a]) & np.isfinite(err[bb])
                    sp = np.flatnonzero(okp)
                    if len(sp) < 4:
                        continue
                    g3 = np.array([f"{x}/{s:g}" for x, s in zip(S["bed"][sp], S["seed"][sp])])
                    ug3, inv3 = np.unique(g3, return_inverse=True)
                    groups3 = [np.flatnonzero(inv3 == g) for g in range(len(ug3))]
                    E = np.stack([err[a][sp], err[bb][sp]])
                    e0, reps = boot_multi(E, wts[sp], groups3, rng)
                    d = reps[:, 0] - reps[:, 1]
                    lo, hi = np.percentile(d, [2.5, 97.5])
                    v = verdict(e0[0] - e0[1], lo, hi, min(e0), unit)
                    tests.append(dict(quantity=quant, hkey=hk, regime=reg, unit=unit, a=a, b=bb,
                                      n_rows=len(sp), n_groups=len(groups3), rms_a=e0[0],
                                      rms_b=e0[1], diff=e0[0] - e0[1], diff_lo=lo, diff_hi=hi,
                                      verdict={"worse": "b better", "better": "a better",
                                               "tie": "tie"}[v]))
        # per bed
        for hk in ("c4", "c2"):
            for bd in sorted(set(T["bed"])):
                for a in arms:
                    ma = (T["est"] == a) & (T["hkey"] == hk) & (T["bed"] == bd)
                    if not ma.any():
                        continue
                    if quant == "displacement":
                        e = T["d_est_um"][ma] - T["d_true_um"][ma]
                        w = T["area_um2"][ma]
                        unit = "um"
                        tr = T["d_true_um"][ma]
                    else:
                        cv = np.isfinite(T["scale_um"][ma])
                        e = T["k_est_per_um"][ma] - T["k_true_per_um"][ma]
                        e = np.where(cv, e / np.abs(T["k_true_per_um"][ma]), e)
                        w = np.where(cv, 1.0, T["area_um2"][ma])
                        unit = "relative" if cv.all() else "per_um"
                        tr = T["k_true_per_um"][ma]
                    ok = np.isfinite(e)
                    row = dict(quantity=quant, hkey=hk, bed=bd, arm=a, unit=unit,
                               n_rows=int(ma.sum()), coverage=float(ok.mean()),
                               truth_rms=rms(tr, T["area_um2"][ma]))
                    if ok.any():
                        row.update(rms=rms(e[ok], w[ok]),
                                   bias=float(np.average(e[ok], weights=w[ok])))
                    beds.append(row)
    write_csv(res / "s1_paired_rank.csv", rank)
    write_csv(res / "s1_paired_tests.csv", tests)
    write_csv(res / "s1_paired_bed.csv", beds)
    return rank, tests


# ---------------------------------------------------------------------- regime tables
def row(table, regime, h, a, b, val_a, val_b, diff, lo, hi, verdict_, unit, source, paired,
        note=""):
    return dict(table=table, regime=regime, h_um=h, arm_a=a, arm_b=b, value_a=val_a,
                value_b=val_b, diff=diff, diff_lo=lo, diff_hi=hi, verdict=verdict_, unit=unit,
                paired=paired, source=source, note=note)


def f(x):
    return float(x) if x not in ("", None) else np.nan


def regime_tables(res):
    disp, curv, junc = [], [], []
    # ---- displacement: R1 head-to-head (families' best arms, paired, lags 1-4 pooled)
    for r in read_csv(RES / "r1_h2h.csv"):
        if r["quantity"] == "displacement" and r["kind"] == "best":
            disp.append(row("disp", f"R1 {r['regime']} |d|/h {r['bin_lo']}-{r['bin_hi']}",
                            f(r["h_um"]), r["est_a"], r["est_b"], f(r["rms_a"]), f(r["rms_b"]),
                            f(r["diff"]), f(r["diff_lo"]), f(r["diff_hi"]), r["better"], "um",
                            "r1_h2h.csv", "yes", "best arm per family chosen on scored data"))
    # ---- displacement: R2 D1 vs mesh per lag (held-out seeds)
    for r in read_csv(RES / "r2_flow_assume.csv"):
        if r["test"].startswith("reference per lag: D1 l1local vs lap-ray"):
            disp.append(row("disp", f"R2 all beds lag {r['lag']}", r["hkey"], r["a"], r["b"],
                            f(r["rms_a"]), f(r["rms_b"]), f(r["diff"]), f(r["diff_lo"]),
                            f(r["diff_hi"]), r["verdict"], "um", "r2_flow_assume.csv", "yes",
                            "seeds 1-2; mesh s selected on seed 0; 87-89% network faces"))
    # ---- curvature: R1 Monge vs D3
    for r in read_csv(RES / "r1_h2h.csv"):
        if r["quantity"] == "curvature" and r["kind"] in ("best", "H2"):
            curv.append(row("curv", f"R1 {r['kind']} {r['regime']} R/h {r['bin_lo']}-"
                            f"{r['bin_hi']}", f(r["h_um"]), r["est_a"], r["est_b"],
                            f(r["rms_a"]), f(r["rms_b"]), f(r["diff"]), f(r["diff_lo"]),
                            f(r["diff_hi"]), r["better"],
                            "relative" if r["regime"] == "curved" else "per_um",
                            "r1_h2h.csv", "yes"))
    # ---- curvature: D4 vs D3 on analytic beds (matched truth, same placements, no interval)
    for r in read_csv(RES / "d4_compare.csv"):
        if r["quantity"].startswith("curvature (matched") and r["d3_off_r2h_rms"]:
            a, b2, b3 = f(r["d4_rec_rms"]), f(r["d3_off_r2h_rms"]), f(r["d3_off_r3h_rms"])
            valid3 = r["d3_off_r3h_valid"] in ("True", "1", "true")
            bestd3 = min(b2, b3) if valid3 else b2
            curv.append(row("curv", f"D4 analytic {r['bed']}", f(r["h_um"]), "D4-indc-1.5h",
                            "D3-off best valid r", a, bestd3, a - bestd3, np.nan, np.nan,
                            "D4 lower" if a < bestd3 else "D3 lower", "relative",
                            "d4_compare.csv", "same beds and placements, no interval",
                            "" if r["d4_floor_ok"] in ("True", "1", "true", "") else
                            "below D4 R/h floor"))
    # ---- curvature: R3 face means on networks (same placements, per estimator faces)
    for r in read_csv(RES / "r3_facemeans.csv"):
        if r["quantity"] == "curvature" and r["variant"] in ("interior", "whole", "extrap",
                                                             "restricted"):
            curv.append(row("curv", f"R3 {r['case']} {r['variant']}", f(r["h_um"]),
                            r["family"], "", f(r["rms"]), np.nan, f(r["minus_interior"]),
                            f(r["minus_interior_lo"]), f(r["minus_interior_hi"]),
                            "vs interior", "per_um", "r3_facemeans.csv",
                            "same volumes; faces per estimator",
                            "restricted = interior truth, a different target"))
    # ---- junctions: R3 best per case (paired over placement, state)
    for r in read_csv(RES / "r3_best.csv"):
        junc.append(row("junc", f"R3 {r['case']} {r['quantity']}", f(r["h_um"]), r["best"],
                        r["runner_up"], f(r["best_mean_um"]), f(r["runner_up_mean_um"]),
                        f(r["diff_um"]), f(r["diff_lo_um"]), f(r["diff_hi_um"]), r["verdict"],
                        "um", "r3_best.csv", "yes", r["artefact"]))
    # ---- S1 paired rows
    for r in read_csv(res / "s1_paired_tests.csv"):
        tgt = disp if r["quantity"] == "displacement" else curv
        tgt.append(row(r["quantity"][:4], f"S1 {r['regime']} lag 1" if tgt is disp else
                       f"S1 {r['regime']}", 4.0 if r["hkey"] == "c4" else 2.0, r["a"], r["b"],
                       f(r["rms_a"]), f(r["rms_b"]), f(r["diff"]), f(r["diff_lo"]),
                       f(r["diff_hi"]), r["verdict"], r["unit"], "s1_paired_tests.csv", "yes",
                       "seeds 3-4, out of sample for every setting"))
    write_csv(res / "s1_regime_disp.csv", disp)
    write_csv(res / "s1_regime_curv.csv", curv)
    write_csv(res / "s1_regime_junc.csv", junc)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="runs/s1")
    ap.add_argument("--results", default=str(RES))
    args = ap.parse_args()
    res = Path(args.results)
    res.mkdir(parents=True, exist_ok=True)
    paired_analysis(Path(args.runs), res)
    regime_tables(res)


if __name__ == "__main__":
    main()
