"""T0 analytic bed: write the bed, run the checks G1 to G5, and a D1 plus evaluator pass.

    uv run --group dev python -W ignore scripts/boundary_motion/t0/run_bed.py --out runs/t0

Writes the bed under <out>/gt/<shape or flow>/s<k>.{json,npz} (manifest <out>/gt/bed.json),
the evaluator's JSON lines and per-face CSVs under <out>/, and the slim, reproducible
summary in docs/boundary_motion/results/: t0_checks.csv (G1 to G5 and REC, the recorded
displacement, volume rate and face-mean kappa; one row per quantity and state),
t0_d1.csv (D1 per flow and estimator), t0_gate.json and t0_bed.png. Wall time is printed,
not written (G6 is judged on the printed number and recorded as a boolean).
"""
from __future__ import annotations

import argparse
import csv
import json
import time
from dataclasses import replace
from pathlib import Path

import numpy as np

from ggm.motion import meshgeom as mg
from ggm.motion import t0
from ggm.motion.estimators import d1_swept_volume
from ggm.motion.evaluate import evaluate, write_results
from ggm.motion.vexp import VirtualExperiment

UM = t0.UM
REPO = Path(__file__).resolve().parents[3]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="runs/t0")
    ap.add_argument("--placements", type=int, default=8)
    ap.add_argument("--d1-spacings", default="4,2")
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--results", default=str(REPO / "docs/boundary_motion/results"))
    args = ap.parse_args()
    t_start = time.perf_counter()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    manifest = t0.write_bed(out / "gt")
    t_bed = time.perf_counter() - t_start
    bed = t0.load_bed(manifest)
    fl = t0.flows()
    checks, plot = [], {}

    # G1, G2, REC on every stored state
    for name, states in bed.items():
        for st in states:
            keep = 4000 if (name in ("torus", "saddle")) else 0
            m = t0.mesh_checks(st, keep_samples=keep, seed=1)
            if keep:
                plot[f"g2_{name}"] = m.pop("samples")
            add = lambda cl, q, v, thr, ok: checks.append(dict(
                clause=cl, bed=name, state=st.state_id, quantity=q, value=_r(v),
                threshold=thr, passed=bool(ok)))
            add("G1", "area_rel_err", m["area_rel_err"], "|x| <= 1e-3",
                abs(m["area_rel_err"]) <= 1e-3)
            if "volume_rel_err" in m:
                add("G1", "volume_rel_err", m["volume_rel_err"], "|x| <= 1e-3",
                    abs(m["volume_rel_err"]) <= 1e-3)
            add("G1", "mean_edge_um", m["mean_edge_um"], "info", True)
            if m["kappa_rel_rms"] is None:
                add("G2", "kappa_max_abs_per_um", m["kappa_max_abs_per_um"], "<= 1e-9",
                    t0.g2_pass(m))
            else:
                add("G2", "kappa_rel_rms" + ("_over_max" if m["type"] == "saddle" else ""),
                    m["kappa_rel_rms"], "<= 0.01", m["kappa_rel_rms"] <= 0.01)
                add("G2", "kappa_sign_mismatch", m["kappa_sign_mismatch"], "== 0",
                    m["kappa_sign_mismatch"] == 0)
            # the same with the mesh's own vertex normal in place of the analytic normal
            if m["kappa_rel_rms_meshnormal"] is None:
                v = m["kappa_max_abs_per_um_meshnormal"]
                add("G2", "kappa_max_abs_per_um_meshnormal", v, "<= 1e-9", v <= 1e-9)
            else:
                v = m["kappa_rel_rms_meshnormal"]
                add("G2", "kappa_rel_rms" + ("_over_max" if m["type"] == "saddle" else "")
                    + "_meshnormal", v, "<= 0.01", v <= 0.01)
                add("G2", "kappa_sign_mismatch_meshnormal", m["kappa_sign_mismatch_meshnormal"],
                    "== 0", m["kappa_sign_mismatch_meshnormal"] == 0)
            # REC: stored displacement, volume rate and face-mean kappa
            flow = fl[name][0] if name in fl else None
            k = states.index(st)
            r = t0.record_checks(st, states[k - 1] if (flow and k) else None, flow)
            kt = 1e-9 if r["kappa_mean_metric"].startswith("abs (") else 1e-3
            qk = {"relative": "kappa_mean_rel_err", "abs (1/um)": "kappa_mean_abs_err_per_um",
                  "abs / max |kappa|": "kappa_mean_err_over_max"}[r["kappa_mean_metric"]]
            add("REC", qk, r["kappa_mean_err"], f"<= {kt:g}", r["kappa_mean_err"] <= kt)
            for q in ("volume_rate_vs_area_v", "volume_rate_vs_dVdt"):
                add("REC", q + "_rel_err", r[q], "<= 1e-6", r[q] <= 1e-6)
            add("REC", "volume_rate_sum", r["volume_rate_sum"], "== 0", r["volume_rate_sum"] == 0)
            if "displacement_err_um" in r:
                add("REC", "displacement_err_um" if k else "displacement_nan_at_s0_err",
                    r["displacement_err_um"], "<= 1e-9", r["displacement_err_um"] <= 1e-9)

    # G3 on every flow state
    g3 = {}
    for name, (flow, _) in fl.items():
        g3[name] = [t0.kinematic_check(flow, st) for st in bed[name]]
        for k in g3[name]:
            ok = t0.g3_pass(k)
            if k["exact"]:
                checks.append(dict(clause="G3", bed=name, state=k["state"],
                                   quantity="residual_um_max", value=_r(max(k["residual_um"])),
                                   threshold="exact (roundoff)", passed=ok))
                continue
            checks.append(dict(clause="G3", bed=name, state=k["state"], quantity="slope",
                               value=_r(k["slope"]), threshold=">= 1", passed=k["slope"] >= 1))
            checks.append(dict(clause="G3", bed=name, state=k["state"],
                               quantity="rel_residual_at_interval_over_100",
                               value=_r(k["rel_at_1_100"]), threshold="< 0.01",
                               passed=k["rel_at_1_100"] < 0.01))
    plot["g3"] = g3

    # G4, G5
    vrows = t0.voxel_volume_check(n_place=args.placements)
    for name in ("sphere", "cylinder", "torus"):
        r4 = [r for r in vrows if r["shape"] == name and r["h_um"] == 4.0]
        worst = max(abs(r["radius_rel_err"]) for r in r4)
        checks.append(dict(clause="G4", bed=name, state=f"{len(r4)} placements",
                           quantity="max_abs_radius_rel_err_h4", value=_r(worst),
                           threshold="<= 0.01", passed=worst <= 0.01))
    slopes = t0.g5_slopes(vrows)
    for name, s in slopes.items():
        for h, e in zip(s["h_um"], s["mean_abs_rel_err"]):
            checks.append(dict(clause="G5", bed=name, state=f"h={h:g}",
                               quantity="mean_abs_volume_rel_err", value=_r(e), threshold="info",
                               passed=True))
        checks.append(dict(clause="G5", bed=name, state="h=4,2,1", quantity="loglog_slope",
                           value=_r(s["slope"]), threshold=">= 1", passed=s["slope"] >= 1))
    plot["g5"] = slopes

    # D1 plus evaluator over the flows
    jsonl = out / "results.jsonl"
    jsonl.unlink(missing_ok=True)
    d1rows = []
    for h_um in [float(x) for x in args.d1_spacings.split(",")]:
        for fi, (name, _) in enumerate(fl.items()):
            runs = d1_runs(bed[name], h_um * UM, args.placements, seed=100 + fi)
            for est, rr in runs.items():
                res, rows = evaluate(rr, voxel_um=h_um, n_boot=args.n_boot, seed=fi,
                                     label=f"T0 {name}, h {h_um:g} um, {est}")
                write_results(res, rows, jsonl, out / f"faces_{name}_{est}_h{h_um:g}.csv")
                d1rows.append(_d1row(name, est, h_um, res, rr))
    plot["d1"] = d1rows
    runtime = time.perf_counter() - t_start

    gate = _gate(checks, runtime)
    res_dir = Path(args.results)
    res_dir.mkdir(parents=True, exist_ok=True)
    _write_csv(res_dir / "t0_checks.csv", checks)
    _write_csv(res_dir / "t0_d1.csv", d1rows)
    (res_dir / "t0_gate.json").write_text(json.dumps(gate, indent=1) + "\n")
    _plot(plot, res_dir / "t0_bed.png")
    print(json.dumps(gate, indent=1))
    print(f"runtime {runtime:.1f} s (bed written in {t_bed:.1f} s)")


# ---------------------------------------------------------------------- D1
def l1_factor(state) -> float:
    """Mean of |n_z| + |n_y| + |n_x| over the truth mesh: naive voxel-face area / true area."""
    nv = mg.tri_vectors(state.mesh.vertices, state.mesh.triangles.astype(np.int64))
    a = np.linalg.norm(nv, axis=1)
    return float(np.abs(nv).sum(1).sum() / a.sum())


def d1_runs(states, h, n_place, seed) -> dict:
    """D1 over consecutive states, `n_place` random sub-voxel placements of the grid; the naive
    area, and the naive area divided by the exact L1 factor of the shape (D-N21)."""
    rng = np.random.default_rng(seed)
    runs = {"D1-naive": [], "D1-L1area": []}
    for _ in range(n_place):
        shift = rng.uniform(0, h, 3)
        ve = VirtualExperiment.covering(t0.DOMAIN["lo"], t0.DOMAIN["hi"], h, sampling="centre",
                                        rigid_shift=tuple(shift))
        meas = [ve.run(s) for s in states]
        for a, b, sb in zip(meas[:-1], meas[1:], states[1:]):
            o = d1_swept_volume(a, b, area="naive")
            # grid point x sees the sample at x - shift: report surface points in sample frame
            o = replace(o, surface_points=o.surface_points - shift)
            runs["D1-naive"].append((sb, o))
            runs["D1-L1area"].append((sb, replace(o, name="D1-L1area",
                                                  face_displacement=o.face_displacement
                                                  * l1_factor(sb))))
    return runs


def _d1row(name, est, h_um, res, rr):
    fd = res["face_displacement"]
    d_true = np.mean([s.faces.displacement[0] for s, _ in rr]) / UM
    nf = res["noise_floor_um"]
    return dict(flow=name, estimator=est, h_um=h_um, n_runs=res["n_runs"],
                true_disp_um_mean=_r(d_true), bias_um=_r(fd["bias_um"]),
                bias_lo=_r(fd["ci95"]["bias_um"][0]), bias_hi=_r(fd["ci95"]["bias_um"][1]),
                rms_um=_r(fd["rms_um"]), rms_lo=_r(fd["ci95"]["rms_um"][0]),
                rms_hi=_r(fd["ci95"]["rms_um"][1]),
                rel_bias=_r(fd["rel_bias"]) if np.isfinite(fd["rel_bias"]) else "",
                surface_mean_um=_r(res["surface"]["mean_um"]),
                surface_p95_um=_r(res["surface"]["p95_um"]),
                noise_floor_um=_r(nf) if nf is not None else "")


# ---------------------------------------------------------------------- output
def _r(v, sig=5):
    if v is None:
        return ""
    v = float(v)
    return 0.0 if v == 0 else float(f"{v:.{sig}g}")


def _write_csv(path, rows):
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def _gate(checks, runtime):
    g = {}
    for cl in ("G1", "G2", "G3", "G4", "G5", "REC"):
        rows = [c for c in checks if c["clause"] == cl and c["threshold"] != "info"]
        g[cl] = {"pass": all(c["passed"] for c in rows), "n_checks": len(rows),
                 "failed": [f"{c['bed']}/{c['state']}/{c['quantity']}" for c in rows
                            if not c["passed"]]}
    g["G6"] = {"pass": runtime < 60, "runtime_under_60s": runtime < 60}
    g["gate_pass"] = all(g[k]["pass"] for k in ("G1", "G2", "G3", "G4", "G5", "G6", "REC"))
    return g


def _plot(p, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(2, 2, figsize=(10, 7.6), constrained_layout=True)
    # (a) G2 scatter, each shape scaled by its max |kappa|
    a = ax[0, 0]
    for key, col in (("g2_torus", "#1f77b4"), ("g2_saddle", "#d62728")):
        s = p[key]
        sc = np.abs(s["kappa_recorded"]).max()
        a.plot(s["kappa_recorded"] / sc, s["kappa_discrete"] / sc, ".", ms=1.5, color=col,
               label=f"{key[3:]} (max |kappa| {sc * UM:.3g} / um)")
    a.plot([-1, 1], [-1, 1], color="0.5", lw=0.8)
    a.set_xlabel("recorded kappa / max |kappa|")
    a.set_ylabel("cotangent kappa on the fine mesh / max |kappa|")
    a.set_title("G2: discrete vs recorded curvature (4000 vertices each)", fontsize=10)
    a.legend(fontsize=8, markerscale=6)
    # (b) G3
    a = ax[0, 1]
    for name, col, sty in (("sphere_shrink", "#1f77b4", "o-"),
                           ("cylinder_shrink", "#2ca02c", "x--")):
        for k in p["g3"][name]:
            a.loglog(k["fractions"], k["rel"], sty, color=col, ms=4, lw=0.8,
                     label=name if k["state"] == "s0" else None)
    a.axhline(0.01, color="0.5", ls=":", lw=1)
    a.text(0.0035, 0.012, "1% of |v| delta", fontsize=8, color="0.4")
    a.set_xlabel("delta (intervals)")
    a.set_ylabel("max residual / (|v| delta)")
    a.set_title("G3: kinematic residual per state (sphere = cylinder)", fontsize=10)
    a.legend(fontsize=8)
    # (c) G5
    a = ax[1, 0]
    for name, col in (("sphere", "#1f77b4"), ("cylinder", "#2ca02c"), ("torus", "#9467bd")):
        s = p["g5"][name]
        a.loglog(s["h_um"], s["mean_abs_rel_err"], "o-", color=col,
                 label=f"{name} (slope {s['slope']:.2f})")
    h = np.array([1, 4.0])
    a.loglog(h, 1e-3 * h, color="0.6", ls="--", lw=0.8, label="slope 1")
    a.set_xticks([1, 2, 4]); a.set_xticklabels(["1", "2", "4"]); a.minorticks_off()
    a.set_xlabel("voxel size h (um)")
    a.set_ylabel("mean |voxel volume error| (relative)")
    a.set_title("G5: voxel volume error, 8 placements per h", fontsize=10)
    a.legend(fontsize=8)
    # (d) D1
    a = ax[1, 1]
    names = list(dict.fromkeys(r["flow"] for r in p["d1"]))
    series = [("D1-naive", 4.0, "#c0504d", "o", -0.21), ("D1-naive", 2.0, "#c0504d", "s", -0.07),
              ("D1-L1area", 4.0, "#1f77b4", "o", 0.07), ("D1-L1area", 2.0, "#1f77b4", "s", 0.21)]
    for est, h, col, mk, dx in series:
        rr = [next((r for r in p["d1"] if r["flow"] == n and r["estimator"] == est
                    and r["h_um"] == h), None) for n in names]
        if any(r is None for r in rr):
            continue
        y = np.array([r["bias_um"] for r in rr])
        lo = np.array([r["bias_lo"] for r in rr]); hi = np.array([r["bias_hi"] for r in rr])
        a.errorbar(np.arange(len(names)) + dx, y, yerr=[y - lo, hi - y], fmt=mk, color=col,
                   capsize=2, ms=4, label=f"{est}, h = {h:g} um")
    a.axhline(0, color="0.6", lw=0.8)
    a.set_xticks(range(len(names)))
    a.set_xticklabels([n.replace("_", "\n") for n in names], fontsize=8)
    a.set_ylabel("bias of face displacement (um)")
    a.set_title("D1 on the flows, 8 placements, 95% intervals", fontsize=10)
    a.legend(fontsize=7)
    fig.suptitle("T0 analytic bed: checks G2, G3, G5 and a D1 pass", fontsize=11)
    fig.savefig(path, dpi=110)


if __name__ == "__main__":
    main()
