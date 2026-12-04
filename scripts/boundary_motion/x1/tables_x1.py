"""X1: slim tables from runs/x1/x1_<dataset>.json (diagnose_x1.py) into docs/boundary_motion/results.

    uv run --group dev python scripts/boundary_motion/x1/tables_x1.py
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
RUNS = ROOT / "runs/x1"
RES = ROOT / "docs/boundary_motion/results"
NAMES = ("twin", "low_angle", "general")
DS = ["T2", "H1", "A-main", "B-main", "C-main", "A-start", "B-start", "C-start"]
TERMS = ("total", "row", "truth", "truth_avg", "truth_trap", "disp", "curv", "estimator")
ASSIGNED = {"C": [1.0, 1.0, 1.0]}       # C: equal M gamma; others: class-model means


def write(path, rows):
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, keys)
        w.writeheader()
        for r in rows:
            w.writerow({k: (f"{v:.5g}" if isinstance(v, float) else v) for k, v in r.items()})


def main():
    R = {d: json.loads((RUNS / f"x1_{d}.json").read_text()) for d in DS}
    dec, truth, curv, bar, trap = [], [], [], [], []
    for d, r in R.items():
        T, ci = r["terms"], r["terms_ci"]
        pl = r["per_placement"]
        L = r["ladder"]
        asg = np.array(ASSIGNED.get(d[0], [0.45, 0.6, 1.0]))
        for c, nm in enumerate(NAMES):
            row = dict(dataset=d, cls=nm)
            for k in TERMS:
                row[f"{k}_pct"] = T[k][c]
                if k in ci:
                    row[f"{k}_lo"], row[f"{k}_hi"] = ci[k]["lo"][c], ci[k]["hi"][c]
            row["sum_of_terms_pct"] = T["sum_of_terms"][c]
            row["residual_pct"] = T["residual_additive"][c]
            for k in ("total", "curv", "truth"):
                v = [p["terms"][k][c] for p in pl.values()]
                row[f"{k}_placement_min"], row[f"{k}_placement_max"] = min(v), max(v)
            dec.append(row)
            bar.append(dict(dataset=d, cls=nm, m_headline=L["H"][c], m_matched=L["M"][c],
                            m_readback=L["TF"][c], assigned=float(asg[c]),
                            headline_vs_matched_pct=100 * (L["H"][c] / L["M"][c] - 1),
                            headline_vs_readback_pct=100 * (L["H"][c] / L["TF"][c] - 1),
                            matched_vs_assigned_pct=100 * (L["M"][c] / asg[c] - 1),
                            readback_vs_assigned_pct=100 * (L["TF"][c] / asg[c] - 1)))
            t = r["truth"]
            truth.append(dict(dataset=d, cls=nm, RR_end0=L["RR0"][c], RR_end1=L["RR1"][c],
                              end1_over_end0_pct=100 * (L["RR1"][c] / L["RR0"][c] - 1),
                              VM=L["VM"][c], M=L["M"][c], RR=L["RR"][c],
                              trap_pct=T["truth_trap"][c], avg_pct=T["truth_avg"][c],
                              window_effect_on_RR_pct=t["window_effect_on_RR_pct"][c],
                              rate_window_min=t["rate_window_min"][0],
                              window_to_trapezoid=t["window_to_trapezoid_ratio"],
                              dt_min=";".join(f"{p['dt']:g}" for p in t["per_interval"])))
            for q in t["trap_by_rel_change"]:
                if q["cls"] == c:
                    trap.append(dict(dataset=d, cls=nm, **{k: v for k, v in q.items()
                                                           if k != "cls"}))
        for q in r["curv"]["rows"]:
            curv.append(dict(dataset=d, **q))
        for c, s in r["curv"]["summary"].items():
            curv.append(dict(dataset=d, cls=NAMES[int(c)], group="all rows", subset="all",
                             substitution_pct=s["substitution_pct"],
                             weighting_pct=s["weighting_pct"], calib_share_pct=s["calib_pct"],
                             bg_weight_frac=s["bg_weight_frac"]))
        # fate split per state (read-back slope of faces present / absent at the next state)
    fate = []
    for d in ("T2", "H1", "A-main", "B-main", "C-main"):
        for s in R[d]["truth"]["per_state_fate"]:
            for c, nm in enumerate(NAMES):
                row = dict(dataset=d, state_in_window=s["state"], cls=nm)
                for k in ("next_present", "next_absent", "prev_present", "prev_absent"):
                    if k in s:
                        row[k] = s[k][c]
                        row[k + "_faces"] = s[k + "_faces"][c]
                fate.append(row)
    write(RES / "x1_decomposition.csv", dec)
    write(RES / "x1_truth.csv", truth)
    write(RES / "x1_truth_trapezoid.csv", trap)
    write(RES / "x1_truth_fate.csv", fate)
    write(RES / "x1_curvature.csv", curv)
    write(RES / "x1_bias_bar.csv", bar)
    # common-scale bias: class-mean of log ratios per realization (main windows)
    summ = {}
    for ref in ("matched", "readback"):
        per = {}
        for d in ("T2", "H1", "A-main", "B-main", "C-main"):
            v = [b[f"headline_vs_{ref}_pct"] for b in bar if b["dataset"] == d]
            per[d] = float(100 * (np.exp(np.mean(np.log1p(np.array(v) / 100))) - 1))
        vals = np.array(list(per.values()))
        allc = [b[f"headline_vs_{ref}_pct"] for b in bar
                if b["dataset"] in ("T2", "H1", "A-main", "B-main", "C-main")]
        summ[ref] = dict(common_scale_by_realization=per, mean=float(vals.mean()),
                         sd=float(vals.std(ddof=1)), min=float(vals.min()),
                         max=float(vals.max()), per_class_min=float(min(allc)),
                         per_class_max=float(max(allc)))
    summ["max_abs_residual_pct"] = float(max(abs(r["residual_pct"]) for r in dec))
    (RES / "x1_summary.json").write_text(json.dumps(summ, indent=1) + "\n")
    print(json.dumps(summ, indent=1))


if __name__ == "__main__":
    main()
