"""R4 analysis: registration recovery, residual-rigid-motion check, face displacement after
registration, and the G-reg gate, from runs/r4/{reg,faces,check}_<bed>.csv.gz.

Judging rule G-reg (PLAN.md R4), read as fixed before the full run (D-20261130-N95):
1. recovery: an arm passes a (bed, spacing) when every draw has rotation error <= 0.05 deg
   and displacement error at the sample centroid <= 1 um; the best arm must pass every
   (bed, spacing).
2. residual check (6-freedom chi2 at 95%): "detects 0.5 um" when at least 90% of the tasks
   flag exact registration plus 0.5 um; "passes at zero" when at most 10% flag exact
   registration.
3. face displacement: area-weighted RMS error of the best arm at most 1.10 x that of exact
   registration on every (bed, spacing) (point estimate; 95% interval reported).
Bootstrap: 1000 resamples over draws (per bed and spacing) or (bed, draw) (pooled), then
faces within each; the ratio is recomputed on every resample (paired: same faces).
Best arm: the arm passing clause 1 on the most (bed, spacing) cells; ties broken by the
largest centroid error over all cells, then the largest rotation error.
The post-hoc bed cyl_anneal0_x2 (D-20261130-N96), when its run files exist, gets its own
rows in every table and the plot but enters neither the gate, the best arm, the pooled rows
nor the "all" rows of r4_check.csv.

Writes (into --results): r4_recovery.csv, r4_recovery_draws.csv, r4_floor.csv,
r4_check.csv, r4_facedisp.csv, r4_gate.json, r4_study.png. No wall-clock times.
Reproduce: uv run --group dev python -W ignore scripts/boundary_motion/r4/analyse_r4.py
"""
from __future__ import annotations

import argparse
import csv
import gzip
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import beds_r4 as B  # noqa: E402

REPO = Path(__file__).resolve().parents[3]
ARMS = ("R0", "R1", "R2", "R3", "R4", "R5", "exact")
HKEYS = ("c4", "a4")
ROT_TOL, CEN_TOL, RATIO_TOL = 0.05, 1.0, 1.10
N_BOOT = 1000


def read(path):
    with gzip.open(path, "rt") as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        for k, v in r.items():
            if k in ("bed", "hkey", "arm", "case"):
                continue
            r[k] = float(v) if v != "" else np.nan
        r["draw"] = int(r["draw"])
    return rows


def fmt(v):
    if isinstance(v, (bool, np.bool_)):
        return str(bool(v))
    if isinstance(v, (int, np.integer)):
        return str(int(v))
    if isinstance(v, (float, np.floating)):
        return "" if not np.isfinite(v) else f"{float(v):.4g}"
    return str(v)


def write_csv(path, rows):
    cols = list(rows[0])
    with open(path, "w", newline="") as f:
        f.write(",".join(cols) + "\n")
        for r in rows:
            f.write(",".join(fmt(r[c]) for c in cols) + "\n")


# ---------------------------------------------------------------------- recovery
def recovery(reg):
    out = []
    for bed in B.ALL_BEDS:
        for hk in HKEYS:
            for arm in ARMS + ("R5-lattice-0.1deg", "R5-lattice-0.2deg"):
                rr = [r for r in reg if r["bed"] == bed and r["hkey"] == hk and r["arm"] == arm]
                if not rr:
                    continue
                rot = np.array([r["rot_err_deg"] for r in rr])
                cen = np.array([r["centre_err_um"] for r in rr])
                mx = np.array([r["max_err_um"] for r in rr])
                lat = arm.startswith("R5-lattice")
                out.append(dict(bed=bed, hkey=hk, arm=arm, n_draws=len(rr),
                                rot_err_max_deg=rot.max(), rot_err_mean_deg=rot.mean(),
                                centre_err_max_um=np.nan if lat else cen.max(),
                                centre_err_mean_um=np.nan if lat else cen.mean(),
                                max_err_max_um=np.nan if lat else mx.max(),
                                pass_rot=bool(rot.max() <= ROT_TOL),
                                pass_centre=False if lat else bool(cen.max() <= CEN_TOL),
                                pass_both=False if lat else bool(rot.max() <= ROT_TOL
                                                                 and cen.max() <= CEN_TOL)))
    return out


def best_arm(rec):
    rec = [r for r in rec if r["bed"] in B.BEDS]          # pre-registered beds only
    score = {}
    for arm in ARMS[:-1]:
        rr = [r for r in rec if r["arm"] == arm]
        cells = {(r["bed"], r["hkey"]) for r in rec if r["arm"] == "exact"}
        # an arm without rows on a cell (R3 on box beds) fails that cell
        npass = sum(r["pass_both"] for r in rr)
        cmax = max(r["centre_err_max_um"] for r in rr)
        rmax = max(r["rot_err_max_deg"] for r in rr)
        score[arm] = (npass, -cmax, -rmax, len(cells))
    order = sorted(score, key=lambda a: score[a], reverse=True)
    return order, score


# ---------------------------------------------------------------------- face displacement
def _index(faces):
    d = {}
    for r in faces:
        d.setdefault((r["bed"], r["hkey"], r["arm"]), []).append(r)
    return d


def paired_arrays(idx, cells, arm):
    """Per group (bed, hkey, draw): arrays (area, err_arm, err_exact) on shared faces."""
    groups = {}
    for (bed, hk) in cells:
        ea = {(r["draw"], r["i"], r["j"]): r for r in idx.get((bed, hk, arm), [])}
        ee = {(r["draw"], r["i"], r["j"]): r for r in idx.get((bed, hk, "exact"), [])}
        for k in sorted(set(ea) & set(ee)):
            a, e = ea[k], ee[k]
            if not (np.isfinite(a["d_est_um"]) and np.isfinite(e["d_est_um"])):
                continue
            g = groups.setdefault((bed, hk, k[0]), [[], [], []])
            g[0].append(a["area_um2"])
            g[1].append(a["d_est_um"] - a["d_true_um"])
            g[2].append(e["d_est_um"] - e["d_true_um"])
    return [tuple(np.array(x) for x in g) for _, g in sorted(groups.items())]


def ratio_stats(groups, rng):
    def stat(gs):
        w = np.concatenate([g[0] for g in gs])
        a = np.concatenate([g[1] for g in gs])
        e = np.concatenate([g[2] for g in gs])
        ra, re = np.sqrt((w * a ** 2).sum() / w.sum()), np.sqrt((w * e ** 2).sum() / w.sum())
        return ra, re, ra / re
    ra, re, q = stat(groups)
    bs = np.empty(N_BOOT)
    for b in range(N_BOOT):
        pick = rng.integers(0, len(groups), len(groups))
        gs = []
        for p in pick:
            w, a, e = groups[p]
            k = rng.integers(0, len(w), len(w))
            gs.append((w[k], a[k], e[k]))
        bs[b] = stat(gs)[2]
    lo, hi = np.percentile(bs, [2.5, 97.5])
    return ra, re, q, lo, hi


def facedisp(faces, rng):
    idx = _index(faces)
    out = []
    cells_all = [(b, h) for b in B.BEDS for h in HKEYS]
    extra = [(b, h) for b in B.EXTRA_BEDS for h in HKEYS]
    rng_x = np.random.default_rng([20261130, 96])        # post-hoc bed: its own stream
    for arm in ARMS[:-1]:
        for cell in cells_all + [("pooled", h) for h in HKEYS] + extra:
            cells = [c for c in cells_all if c[1] == cell[1]] if cell[0] == "pooled" else [cell]
            groups = paired_arrays(idx, cells, arm)
            if not groups:
                continue
            ra, re, q, lo, hi = ratio_stats(groups, rng_x if cell in extra else rng)
            out.append(dict(bed=cell[0], hkey=cell[1], arm=arm, n_groups=len(groups),
                            n_faces=int(sum(len(g[0]) for g in groups)), rms_arm_um=ra,
                            rms_exact_um=re, ratio=q, ratio_lo=lo, ratio_hi=hi,
                            pass_ratio=bool(q <= RATIO_TOL)))
    return out


# ---------------------------------------------------------------------- residual check
def check_table(chk):
    out = []
    cases = ("exact", "exact+0.5um", "exact+1um", "exact+2um", "truth-field") + ARMS[:-1]
    for bed in B.ALL_BEDS + ("all",):
        for case in cases:
            rr = [r for r in chk if r["case"] == case
                  and (r["bed"] == bed or (bed == "all" and r["bed"] in B.BEDS))]
            if not rr:
                continue
            se = np.array([[r[f"se_db{k}_um"] for k in range(3)] for r in rr])
            out.append(dict(bed=bed, case=case, n_tasks=len(rr),
                            n_flag6=int(sum(r["flag6"] for r in rr)),
                            frac_flag6=np.mean([r["flag6"] for r in rr]),
                            n_flag3=int(sum(r["flag3"] == 1 for r in rr)),
                            chi2_6_median=float(np.median([r["chi2_6"] for r in rr])),
                            db_mean_um=float(np.mean([r["db_um"] for r in rr])),
                            se_db_rms_um=float(np.sqrt(np.mean(se ** 2)))))
    return out


# ---------------------------------------------------------------------- plot
def plot(rec_draws, fd, chk, best, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    beds = [b for b in B.ALL_BEDS if any(r["bed"] == b for r in rec_draws)]
    ticks = [b.replace("_", "\n", 1) + ("\n(post hoc)" if b in B.EXTRA_BEDS else "")
             for b in beds]
    arms = list(ARMS[:-1])
    cols = {"R0": "#9e9e9e", "R1": "#7b9fd4", "R2": "#2f6db5", "R3": "#e0a030", "R4": "#c0392b",
            "R5": "#2e8b57"}
    fig, ax = plt.subplots(2, 2, figsize=(12, 8.5))
    seen = set()
    for k, (q, tol, lab) in enumerate((("centre_err_um", CEN_TOL, "centroid error (um)"),
                                       ("rot_err_deg", ROT_TOL, "rotation error (deg)"))):
        a = ax[0, k]
        for j, arm in enumerate(arms):
            for b, bed in enumerate(beds):
                for hk, mk in (("c4", "o"), ("a4", "^")):
                    v = [r[q] for r in rec_draws if r["bed"] == bed and r["hkey"] == hk
                         and r["arm"] == arm]
                    if v:
                        x = b + (j - 2.5) * 0.13 + (0.03 if hk == "a4" else -0.03)
                        leg = arm if (hk == "c4" and arm not in seen) else None
                        seen.add(arm)
                        a.scatter([x] * len(v), np.maximum(v, 1e-4), s=12, marker=mk,
                                  color=cols[arm], label=leg)
        if k == 0:
            for b, bed in enumerate(beds):
                v = [r["db_um"] for r in chk if r["bed"] == bed and r["case"] == "truth-field"]
                a.scatter([b + 0.45] * len(v), np.maximum(v, 1e-4), s=18, marker="x", color="k",
                          label="rigid part of true motion" if b == 0 else None)
        a.axhline(tol, color="k", lw=0.8, ls="--")
        a.set_yscale("log")
        a.set_xticks(range(len(beds)), ticks, fontsize=8)
        a.set_ylabel(lab)
        a.set_title(f"{'ab'[k]}) {lab}, every draw (o c4, ^ a4; 0 drawn at 1e-4); "
                    "dashed: G-reg", fontsize=9)
        if k == 0:
            a.legend(fontsize=7, ncol=3)
    a = ax[1, 0]
    for j, arm in enumerate(arms):
        for b, bed in enumerate(beds):
            for hk, mk in (("c4", "o"), ("a4", "^")):
                r = [x for x in fd if x["bed"] == bed and x["hkey"] == hk and x["arm"] == arm]
                if r:
                    r = r[0]
                    x = b + (j - 2.5) * 0.13 + (0.03 if hk == "a4" else -0.03)
                    a.errorbar(x, r["ratio"], [[r["ratio"] - r["ratio_lo"]],
                                               [r["ratio_hi"] - r["ratio"]]],
                               fmt=mk, ms=4, color=cols[arm], lw=0.8)
    a.axhline(RATIO_TOL, color="k", lw=0.8, ls="--")
    a.axhline(1.0, color="k", lw=0.5)
    a.set_yscale("log")
    a.set_xticks(range(len(beds)), ticks, fontsize=8)
    a.set_ylabel("face RMS error / exact registration")
    a.set_title("c) face RMS error after registration / exact (95% interval)", fontsize=10)
    a = ax[1, 1]
    cases = ("exact", "exact+0.5um", "exact+1um", "exact+2um", "truth-field")
    for b, bed in enumerate(beds):
        for c, case in enumerate(cases):
            v = [r["chi2_6"] for r in chk if r["bed"] == bed and r["case"] == case]
            a.scatter([b + (c - 2) * 0.15] * len(v), np.maximum(v, 1e-2), s=12,
                      color=plt.cm.viridis(c / 4), label=case if b == 0 else None)
    a.axhline(12.592, color="k", lw=0.8, ls="--")
    a.set_yscale("log")
    a.set_xticks(range(len(beds)), ticks, fontsize=8)
    a.set_ylabel("chi2 (6 dof) of the rigid part")
    a.set_title("d) residual-rigid-motion check (0 drawn at 0.01); dashed: 95%", fontsize=10)
    a.legend(fontsize=7)
    fig.suptitle(f"R4 registration arms (best arm by G-reg clause 1: {best})")
    fig.tight_layout()
    fig.savefig(path, dpi=110, metadata={"Software": None})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="runs")
    ap.add_argument("--results", default=str(REPO / "docs/boundary_motion/results"))
    a = ap.parse_args()
    d = Path(a.runs) / "r4"
    res = Path(a.results)
    res.mkdir(parents=True, exist_ok=True)
    reg, faces, chk = [], [], []
    for bed in B.ALL_BEDS:
        if bed in B.EXTRA_BEDS and not (d / f"reg_{bed}.csv.gz").exists():
            continue
        reg += read(d / f"reg_{bed}.csv.gz")
        faces += read(d / f"faces_{bed}.csv.gz")
        chk += read(d / f"check_{bed}.csv.gz")
    rng = np.random.default_rng(20261130)
    rec = recovery(reg)
    order, score = best_arm(rec)
    best = order[0]
    fd = facedisp(faces, rng)
    ct = check_table(chk)
    draws = [dict(bed=r["bed"], hkey=r["hkey"], draw=r["draw"], arm=r["arm"],
                  rot_err_deg=r["rot_err_deg"], centre_err_um=r["centre_err_um"],
                  max_err_um=r["max_err_um"], err_rv_z_deg=r["err_rv_z_deg"],
                  edge_crit=r["edge_crit"], label_mismatch=r["label_mismatch"])
             for r in reg]
    floor = [dict(bed=r["bed"], hkey=r["hkey"], draw=r["draw"], db_um=r["db_um"],
                  dw_deg=r["dw_deg"], chi2_6=r["chi2_6"], flag6=int(r["flag6"]),
                  se_db_rms_um=float(np.sqrt(np.mean([r[f"se_db{k}_um"] ** 2
                                                      for k in range(3)]))))
             for r in chk if r["case"] == "truth-field"]
    write_csv(res / "r4_recovery.csv", rec)
    write_csv(res / "r4_recovery_draws.csv", draws)
    write_csv(res / "r4_floor.csv", floor)
    write_csv(res / "r4_check.csv", ct)
    write_csv(res / "r4_facedisp.csv", fd)
    cells = [(b, h) for b in B.BEDS for h in HKEYS]
    rb = {(r["bed"], r["hkey"]): r for r in rec if r["arm"] == best}
    c1_fail = [f"{b}/{h}" for b, h in cells if not rb.get((b, h), {}).get("pass_both", False)]
    call = {r["case"]: r for r in ct if r["bed"] == "all"}
    det = call["exact+0.5um"]["frac_flag6"]
    zero = call["exact"]["frac_flag6"]
    fb = {(r["bed"], r["hkey"]): r for r in fd if r["arm"] == best}
    c3_fail = [f"{b}/{h}" for b, h in cells if not fb[(b, h)]["pass_ratio"]]
    gate = dict(
        best_arm=best, arm_order=order,
        arm_cells_passed={k: int(v[0]) for k, v in score.items()}, n_cells=len(cells),
        clause1_recovery=dict(rot_tol_deg=ROT_TOL, centre_tol_um=CEN_TOL,
                              failing_cells=c1_fail, passed=not c1_fail),
        clause2_check=dict(detect_0p5um_fraction=det, flag_at_zero_fraction=zero,
                           detects=bool(det >= 0.9), passes_at_zero=bool(zero <= 0.1),
                           passed=bool(det >= 0.9 and zero <= 0.1)),
        clause3_facedisp=dict(ratio_tol=RATIO_TOL, failing_cells=c3_fail,
                              pooled={h: fb[("pooled", h)]["ratio"] for h in HKEYS},
                              passed=not c3_fail),
        clause4_compute="under an hour (stated in findings; no wall-clock in results)",
        gate_pass=bool(not c1_fail and det >= 0.9 and zero <= 0.1 and not c3_fail),
    )
    (res / "r4_gate.json").write_text(json.dumps(gate, indent=1, default=float) + "\n")
    plot(draws, fd, chk, best, res / "r4_study.png")
    print(json.dumps(gate, indent=1, default=float))


if __name__ == "__main__":
    main()
