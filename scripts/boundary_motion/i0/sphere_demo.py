"""I0 acceptance demo: a sphere of radius 40 um shrinking by 4 um, voxelized at h = 4 and 2 um.

Groundtruth states are written and read back through the groundtruth format, voxelized by
the virtual experiment (centre-point sampling), measured by the D1 reference estimator
(naive voxel-face area, and the same with the cubic Crofton factor), and scored by the
evaluator over 8 seeds (random sub-voxel sphere centres) per spacing. A zero-motion pair with
5% boundary label noise exercises the noise floor.

    uv run python scripts/boundary_motion/i0/sphere_demo.py --out runs/i0

Writes <out>/results.jsonl, <out>/faces_*.csv, <out>/gt/*, <out>/measured/*, and the slim
summary docs/boundary_motion/results/i0_sphere.csv plus i0_sphere.png and i0_gate.json.
"""
from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np

from ggm.motion.analytic import sphere_state
from ggm.motion.estimators import d1_swept_volume
from ggm.motion.evaluate import evaluate, write_results
from ggm.motion.groundtruth import load_state, save_state
from ggm.motion.vexp import VirtualExperiment

UM = 1e-3
R0, R1, L = 40.0, 36.0, 112.0          # um
REPO = Path(__file__).resolve().parents[3]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="runs/i0")
    ap.add_argument("--seeds", type=int, default=8)
    ap.add_argument("--spacings", default="4,2")
    ap.add_argument("--n-boot", type=int, default=2000)
    args = ap.parse_args()
    t_start = time.perf_counter()
    out = Path(args.out)
    for sub in ("gt", "measured"):
        (out / sub).mkdir(parents=True, exist_ok=True)
    jsonl = out / "results.jsonl"
    jsonl.unlink(missing_ok=True)
    dom = {"lo": [0.0] * 3, "hi": [L * UM] * 3}
    summary = []
    spacings = [float(h) for h in args.spacings.split(",")]
    for h in spacings:
        runs = {"D1-naive": [], "D1-crofton": []}
        for seed in range(args.seeds):
            rng = np.random.default_rng(1000 + seed)
            c = (L / 2 + rng.uniform(0, h, 3)) * UM
            s0 = sphere_state("s0", c, R0 * UM, 0.0, velocity=-(R0 - R1) * UM, domain=dom)
            s1 = sphere_state("s1", c, R1 * UM, 1.0, velocity=-(R0 - R1) * UM,
                              prev_radius=R0 * UM, prev_state="s0", dt=1.0, domain=dom)
            for s in (s0, s1):
                s.time_unit = "interval"
            tag = f"h{h:g}_seed{seed}"
            save_state(s0, out / "gt" / f"{tag}_s0")
            save_state(s1, out / "gt" / f"{tag}_s1")
            s0, s1 = load_state(out / "gt" / f"{tag}_s0"), load_state(out / "gt" / f"{tag}_s1")
            ve = VirtualExperiment.covering(dom["lo"], dom["hi"], h * UM, sampling="centre", seed=seed)
            A, B = ve.run(s0), ve.run(s1)
            if seed == 0:
                A.save(out / "measured" / f"{tag}_s0")
                B.save(out / "measured" / f"{tag}_s1")
            for area in ("naive", "crofton"):
                runs[f"D1-{area}"].append((s1, d1_swept_volume(A, B, area=area)))
        for name, rr in runs.items():
            res, rows = evaluate(rr, voxel_um=h, n_boot=args.n_boot, seed=int(h * 10),
                                 label=f"I0 sphere R {R0:g}->{R1:g} um, h {h:g} um, {name}")
            write_results(res, rows, jsonl, out / f"faces_{name}_h{h:g}.csv")
            summary.append(_row(res, h, name))
    # zero-motion bed with boundary label noise: noise floor
    for h in spacings:
        rr = []
        for seed in range(args.seeds):
            rng = np.random.default_rng(2000 + seed)
            c = (L / 2 + rng.uniform(0, h, 3)) * UM
            s0 = sphere_state("s0", c, R0 * UM, 0.0, domain=dom)
            s1 = sphere_state("s1", c, R0 * UM, 1.0, prev_radius=R0 * UM, prev_state="s0",
                              dt=1.0, domain=dom)
            ve0 = VirtualExperiment.covering(dom["lo"], dom["hi"], h * UM, label_noise=0.05,
                                             seed=2 * seed)
            ve1 = VirtualExperiment.covering(dom["lo"], dom["hi"], h * UM, label_noise=0.05,
                                             seed=2 * seed + 1)
            rr.append((s1, d1_swept_volume(ve0.run(s0), ve1.run(s1), area="crofton")))
        res, rows = evaluate(rr, voxel_um=h, n_boot=args.n_boot, seed=7,
                             label=f"I0 zero motion R {R0:g} um, 5% label noise, h {h:g} um, D1-crofton")
        write_results(res, rows, jsonl, out / f"faces_zero_h{h:g}.csv")
        summary.append(_row(res, h, "D1-crofton zero-motion 5% noise"))
    runtime = time.perf_counter() - t_start

    res_dir = REPO / "docs/boundary_motion/results"
    res_dir.mkdir(parents=True, exist_ok=True)
    with open(res_dir / "i0_sphere.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(summary[0]))
        w.writeheader()
        w.writerows(summary)
    gate = _gate(summary, runtime)
    (res_dir / "i0_gate.json").write_text(json.dumps(gate, indent=1) + "\n")
    _plot(summary, res_dir / "i0_sphere.png")
    print(json.dumps(gate, indent=1))


def _row(res, h, name):
    fd = res["face_displacement"]
    return dict(estimator=name, h_um=h, n_runs=res["n_runs"],
                bias_um=round(fd["bias_um"], 5), bias_lo=round(fd["ci95"]["bias_um"][0], 5),
                bias_hi=round(fd["ci95"]["bias_um"][1], 5),
                rms_um=round(fd["rms_um"], 5), rms_lo=round(fd["ci95"]["rms_um"][0], 5),
                rms_hi=round(fd["ci95"]["rms_um"][1], 5), rms_vox=round(fd["rms_vox"], 5),
                rel_bias=round(fd["rel_bias"], 5),
                spread_um=round(float(np.sqrt(max(fd["rms_um"] ** 2 - fd["bias_um"] ** 2, 0))), 5),
                surface_mean_um=round(res["surface"]["mean_um"], 4) if res.get("surface") else "",
                surface_p95_um=round(res["surface"]["p95_um"], 4) if res.get("surface") else "",
                noise_floor_um=round(res["noise_floor_um"], 5) if res["noise_floor_um"] is not None else "",
                wall_s_max=round(res["cost"]["wall_s_max"], 3))


def _gate(summary, runtime):
    g = {r["estimator"] + f"@{r['h_um']:g}": r for r in summary}
    n4, n2 = g["D1-naive@4"], g["D1-naive@2"]
    c4, c2 = g["D1-crofton@4"], g["D1-crofton@2"]
    # naive area is 3/2 of the true area on average, so the estimate is 2/3 of the truth and
    # the error is +1/3 of |d| (toward zero): rel_bias = bias / rms(truth) = +1/3
    out = {
        "literal_clause_naive_rms_h2_lt_h4": n2["rms_um"] < n4["rms_um"],
        "naive_rms_um": [n4["rms_um"], n2["rms_um"]],
        "naive_rel_bias": [n4["rel_bias"], n2["rel_bias"]],
        "naive_rel_bias_expected": 1 / 3,
        "naive_spread_um": [n4["spread_um"], n2["spread_um"]],
        "amended_a_naive_bias_matches_analytic": all(abs(r["rel_bias"] - 1 / 3) < 0.01 for r in (n4, n2)),
        "amended_b_naive_spread_falls": n2["spread_um"] < n4["spread_um"],
        "amended_c_crofton_rms_h2_lt_h4_ci_disjoint": c2["rms_hi"] < c4["rms_lo"],
        "crofton_rms_um": [c4["rms_um"], c2["rms_um"]],
        "runtime_s": round(runtime, 1),
        "runtime_under_120s": runtime < 120,
    }
    out = {k: (bool(v) if isinstance(v, (bool, np.bool_)) else v) for k, v in out.items()}
    out["amended_gate_pass"] = all(out[k] for k in out if k.startswith("amended_")) \
        and out["runtime_under_120s"]
    return out


def _plot(summary, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.6), constrained_layout=True)
    for name, col, dx in (("D1-naive", "#c0504d", 0.97), ("D1-crofton", "#1f77b4", 1.03)):
        rows = sorted([r for r in summary if r["estimator"] == name], key=lambda r: r["h_um"])
        h = np.array([r["h_um"] for r in rows]) * dx
        for k, key in enumerate(("bias", "rms")):
            y = np.array([r[f"{key}_um"] for r in rows])
            lo = np.array([r[f"{key}_lo"] for r in rows])
            hi = np.array([r[f"{key}_hi"] for r in rows])
            ax[k].errorbar(h, y, yerr=[y - lo, hi - y], marker="o", color=col, label=name,
                           capsize=3)
    ax[0].axhline(0, color="0.6", lw=0.8)
    ax[0].axhline(4 / 3, color="#c0504d", ls=":", lw=1)
    ax[0].text(2.0, 1.17, "analytic, naive area: +4/3 um", fontsize=8, color="#c0504d")
    ax[0].set_title("bias of face displacement (um)", fontsize=10)
    ax[1].set_yscale("log")
    ax[1].set_title("RMS error of face displacement (um)", fontsize=10)
    for a in ax:
        a.set_xscale("log")
        a.set_xticks([2, 4]); a.set_xticklabels(["2", "4"]); a.minorticks_off()
        a.set_xlabel("voxel size h (um)")
    ax[1].legend(fontsize=8)
    fig.suptitle("I0: sphere 40 -> 36 um (true d = -4 um), 8 seeds per h, 95% bootstrap intervals",
                 fontsize=10)
    fig.savefig(path, dpi=130)


if __name__ == "__main__":
    main()
