"""T1 acceptance run: the five front-tracker geometries, written as groundtruth and checked,
plus "voronoi_indep", the cluster with independent random face speeds (no exact solution).

For each geometry: build the network, evolve it over 5 snapshot intervals (6 states), write
every state in the groundtruth format with fine labels; then reload the states, compare
label volumes with mesh volumes, compare with the exact solution of that geometry, voxelize
at h = 4 um through the virtual experiment, and pass consecutive pairs through D1 and the
evaluator.

    uv run --group dev python -W ignore scripts/boundary_motion/t1/run_t1.py --out runs/t1

Writes <out>/<geometry>/*.npz|json (groundtruth), <out>/<geometry>/measured/*.npz,
<out>/results.jsonl, and the slim t1_geometries.csv, t1_exact.csv, t1_gate.json and
t1_geometries.png in --results (default docs/boundary_motion/results, the committed copy).
Runtimes go to stdout only.
"""
from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np

from ggm.motion.estimators import d1_swept_volume
from ggm.motion.evaluate import evaluate, write_results
from ggm.motion.fronttrack import geometries as G
from ggm.motion.fronttrack import run, write_run
from ggm.motion.fronttrack.output import FINE_SPACING
from ggm.motion.groundtruth import load_state
from ggm.motion.vexp import VirtualExperiment

UM = 1e-3
REPO = Path(__file__).resolve().parents[3]
GEOMS = ("sphere", "cylinder", "tricrystal", "four_grains", "voronoi", "voronoi_indep")
GATED = GEOMS[:5]                    # the five geometries of the T1 gate
INDEP_EDGE = 8 * UM                  # 2 h: at 4 um the incompatible junctions crush triangles


def build(name):
    if name == "voronoi_indep":
        return G.voronoi(edge=INDEP_EDGE, compatible=False)
    return getattr(G, name)()
TIMES = np.arange(6.0)
H = 4 * UM


def exact_rows(name, net, snaps, states):
    """Rows (quantity, time, tracker, exact) in um against the geometry's exact solution."""
    m, rows = net.meta, []
    for s in snaps:
        t = s.time
        if name == "sphere":
            r = np.linalg.norm(s.X - np.array(m["center"]), axis=1).mean()
            rows.append(("radius_um", t, r, np.sqrt(m["radius0"] ** 2 - 4 * m["M_gamma"] * t)))
        elif name == "cylinder":
            r = np.hypot(s.X[:, 1] - m["center_yx"][0], s.X[:, 2] - m["center_yx"][1]).mean()
            rows.append(("radius_um", t, r,
                         G.cylinder_radius(t, m["radius0"], m["M_gamma"], m["c"])))
        elif name == "tricrystal":
            _, chain = net.chains()[0]
            rows.append(("triple_line_y_um", t, s.X[chain, 1].mean(),
                         m["y_triple0"] + m["speed"] * t))
            wall = net.wall[:, 2] & (net.n_grains == 2)
            rows.append(("wall_contact_y_um", t, s.X[wall, 1].mean(),
                         m["y_wall0"] + m["speed"] * t))
        elif name == "four_grains":
            q = s.X[net.quad_points[0]]
            e = net.exact["flow"](np.array(m["quad_point0"]), t)
            for k, ax in enumerate("zyx"):
                rows.append((f"quad_point_{ax}_um", t, q[k], e[k]))
        elif name == "voronoi_indep":
            # no exact solution: each face's mean displacement against its prescribed c t
            d = np.sum([q.face_displacement for q in snaps[1:] if q.time <= t], axis=0) \
                if t > 0 else np.zeros(len(net.pairs))
            for f, (law, x) in enumerate(zip(net.laws, d)):
                i, j = net.pairs[f]
                rows.append((f"face_{i}_{j}_disp_um", t, x, law.c * t))
        elif name == "voronoi":
            ev = G.voronoi_volumes(net, t)
            for g, a, b in zip(net.grain_ids, s.grain_volume, ev):
                rows.append((f"grain_{g}_radius_um", t, (0.75 * a / np.pi) ** (1 / 3),
                             (0.75 * b / np.pi) ** (1 / 3)))
    return [dict(geometry=name, quantity=q, time=t, tracker_um=a / UM, exact_um=b / UM)
            for q, t, a, b in rows]


def label_mismatch(name, net, state, t, n=100000):
    """Fraction of fine voxels whose label differs from the exact label field (where one
    exists in closed form)."""
    if name not in ("four_grains", "voronoi"):
        return None
    rng = np.random.default_rng(0)
    lab = state.fine.labels
    idx = rng.integers(0, lab.shape, (n, 3))
    pts = state.fine.origin + state.fine.spacing * idx
    fn = G.four_grains_labels if name == "four_grains" else G.voronoi_labels
    return float((fn(net, pts, t) != lab[idx[:, 0], idx[:, 1], idx[:, 2]]).mean())


def one(name, out, jsonl, n_boot):
    t0 = time.perf_counter()
    net = build(name)
    snaps = run(net, TIMES)
    states = write_run(net, snaps, out / name)
    t_run = time.perf_counter() - t0
    # ---- checks, outside the timed part
    states = [load_state(out / name / s.state_id) for s in states]     # validates
    vol_err, breaks = 0.0, 0
    for st in states:
        lab = st.fine.labels
        vl = np.bincount(lab.ravel(), minlength=int(st.grains.grain_id.max()) + 1)
        vl = vl[st.grains.grain_id] * float(np.prod(st.fine.spacing))
        vol_err = max(vol_err, float(np.abs(vl / st.grains.volume - 1).max()))
        fine = json.loads(st.notes)["fine"]
        breaks += fine["chain_breaks"] + fine.get("region_conflicts", 0)
    ex = exact_rows(name, net, snaps, states)
    if name == "voronoi_indep":                    # reference is c t, not an exact solution
        ex_err, ex_abs = None, None
    else:
        ex_err = max(abs(r["tracker_um"] / r["exact_um"] - 1) for r in ex)
        ex_abs = max(abs(r["tracker_um"] - r["exact_um"]) for r in ex)
    ve = VirtualExperiment.covering(net.lo, net.hi, H, sampling="centre")
    (out / name / "measured").mkdir(exist_ok=True)
    vols = [ve.run(st) for st in states]
    for st, v in zip(states, vols):
        v.save(out / name / "measured" / st.state_id)
    d1 = {}
    for area in ("naive", "crofton"):
        runs = [(states[k], d1_swept_volume(vols[k - 1], vols[k], area=area))
                for k in range(1, len(states))]
        res, rows = evaluate(runs, voxel_um=H / UM, n_boot=n_boot, seed=1,
                             label=f"T1 {name}, h 4 um, D1-{area}")
        write_results(res, rows, jsonl, out / name / f"faces_D1-{area}.csv")
        d1[area] = res
    disp = np.concatenate([s.face_displacement for s in snaps[1:]])
    qmin = min(s.info["min_quality"] for s in snaps)
    laws = sorted({l.name for l in net.laws})
    fd = {a: d1[a]["face_displacement"] for a in d1}
    row = dict(
        geometry=name, law="+".join(laws), grains=len(net.grain_ids), faces=len(net.pairs),
        triple_lines=len(states[0].junctions.tl_grains), quad_points=len(net.quad_points),
        vertices=len(net.X), triangles=len(net.tris),
        mesh_edge_um=round(net.meta["mesh_edge_mm"] / UM, 2),
        states=len(states), steps=sum(s.steps for s in snaps),
        min_quality=round(qmin, 3),
        face_disp_rms_um=round(float(np.sqrt((disp ** 2).mean())) / UM, 3),
        face_disp_max_um=round(float(np.abs(disp).max()) / UM, 3),
        patch_disp_max_um=round(max(float(np.abs(s.tri_displacement).max())
                                    for s in snaps[1:]) / UM, 3),
        label_vs_mesh_volume_max_rel=float(f"{vol_err:.2e}"),
        exact_max_rel=None if ex_err is None else float(f"{ex_err:.2e}"),
        exact_max_abs_um=None if ex_abs is None else float(f"{ex_abs:.2e}"),
        label_vs_exact_mismatch=label_mismatch(name, net, states[-1], TIMES[-1]),
        label_chain_breaks=breaks,
        d1_naive_rms_um=round(fd["naive"]["rms_um"], 3),
        d1_naive_bias_um=round(fd["naive"]["bias_um"], 3),
        d1_crofton_rms_um=round(fd["crofton"]["rms_um"], 3),
        d1_crofton_bias_um=round(fd["crofton"]["bias_um"], 3),
        faces_matched=d1["naive"]["n_faces_matched"], faces_truth=d1["naive"]["n_faces_truth"],
        surface_mean_um=round(d1["naive"]["surface"]["mean_um"], 3))
    mb = sum(f.stat().st_size for f in (out / name).glob("*.npz")) / 1e6
    print(f"{name:12s} run+write {t_run:5.1f} s, checks {time.perf_counter() - t0 - t_run:5.1f}"
          f" s, steps {row['steps']}, groundtruth npz {mb:.1f} MB")
    return row, ex, t_run, (net, snaps, states)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="runs/t1")
    ap.add_argument("--only", default=",".join(GEOMS))
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--results", default=str(REPO / "docs/boundary_motion/results"),
                    help="folder for the slim CSV, gate JSON and plot (default: the committed "
                         "docs/boundary_motion/results)")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    jsonl = out / "results.jsonl"
    jsonl.unlink(missing_ok=True)
    names = [n for n in GEOMS if n in args.only.split(",")]
    rows, exact, times, keep = [], [], {}, {}
    for name in names:
        row, ex, t_run, k = one(name, out, jsonl, args.n_boot)
        rows.append(row)
        exact += [dict(r, tracker_um=round(r["tracker_um"], 5), exact_um=round(r["exact_um"], 5))
                  for r in ex]
        times[name] = t_run
        keep[name] = k
    if names != list(GEOMS):
        print(json.dumps(rows, indent=1))
        return
    res = Path(args.results)
    res.mkdir(parents=True, exist_ok=True)
    for path, data in ((res / "t1_geometries.csv", rows), (res / "t1_exact.csv", exact)):
        with open(path, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(data[0]))
            w.writeheader()
            w.writerows(data)
    by = {r["geometry"]: r for r in rows}
    gated = [by[g] for g in GATED]
    gate = {
        "five_geometries_ran_6_states": all(r["states"] == 6 for r in gated) and len(gated) == 5,
        "each_under_60s": all(times[g] < 60 for g in GATED),
        "states_validate_and_reload": True,           # load_state validates; it raised otherwise
        "label_vs_mesh_volume_max_rel": {g: by[g]["label_vs_mesh_volume_max_rel"] for g in by},
        "label_vs_mesh_volume_within_1pct": all(r["label_vs_mesh_volume_max_rel"] < 0.01
                                                for r in gated),
        "sphere_radius_max_rel": by["sphere"]["exact_max_rel"],
        "sphere_radius_within_1pct": by["sphere"]["exact_max_rel"] < 0.01,
        "voxelized_d1_evaluator_all_faces_matched": all(
            r["faces_matched"] == r["faces_truth"] for r in gated),
        "no_topology_change": "connectivity is fixed; Voronoi cluster ran (stop rule not used)",
    }
    gate["gate_pass"] = all(v for v in gate.values() if isinstance(v, bool))
    vi = by["voronoi_indep"]
    gate["voronoi_indep_extra"] = {      # not part of the T1 gate (D-20261130-N37)
        "mesh_edge_um": vi["mesh_edge_um"],
        "under_60s": times["voronoi_indep"] < 60,
        "states_validate_and_reload": True,
        "label_vs_mesh_volume_max_rel": vi["label_vs_mesh_volume_max_rel"],
        "label_vs_mesh_volume_within_1pct": vi["label_vs_mesh_volume_max_rel"] < 0.01,
        "voxelized_d1_evaluator_all_faces_matched": vi["faces_matched"] == vi["faces_truth"],
        "label_chain_breaks_all_states": vi["label_chain_breaks"],   # > 0: faces fold
    }
    (res / "t1_gate.json").write_text(json.dumps(gate, indent=1) + "\n")
    plot(keep, exact, res / "t1_geometries.png")
    print(json.dumps(gate, indent=1))
    print("run+write seconds:", {k: round(v, 1) for k, v in times.items()})


def plot(keep, exact, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap
    cmap = ListedColormap(plt.get_cmap("tab10").colors)
    fig, ax = plt.subplots(2, 6, figsize=(19, 6.6), constrained_layout=True)
    titles = dict(sphere="sphere, v = M gamma kappa", cylinder="cylinder, v = M gamma kappa + c",
                  tricrystal="tricrystal (grim reaper), M gamma kappa",
                  four_grains="four grains, spatially varying v",
                  voronoi="Voronoi 9 grains, constant v per face",
                  voronoi_indep="Voronoi, independent v per face (8 um mesh)")
    for c, name in enumerate(GEOMS):
        net, snaps, states = keep[name]
        f0, f1 = states[0].fine, states[-1].fine
        iz = f0.labels.shape[0] // 2
        a0, a1 = f0.labels[iz], f1.labels[iz]
        ext = [0, net.hi[2] / UM, 0, net.hi[1] / UM]
        ax[0, c].imshow(a1, origin="lower", extent=ext, cmap=cmap, vmin=0.5, vmax=10.5,
                        interpolation="nearest", alpha=0.75)
        edge = np.zeros(a0.shape, bool)
        edge[1:] |= a0[1:] != a0[:-1]
        edge[:, 1:] |= a0[:, 1:] != a0[:, :-1]
        yy, xx = np.nonzero(edge)
        s = f0.spacing[1] / UM
        ax[0, c].plot((xx + 0.5) * s, (yy + 0.5) * s, ",", color="k")
        ax[0, c].set_title(titles[name], fontsize=9)
        ax[0, c].set_xlabel("x (um)", fontsize=8)
        ax[0, c].set_ylabel("y (um)", fontsize=8)
        rows = [r for r in exact if r["geometry"] == name]
        for q in sorted({r["quantity"] for r in rows}):
            rr = [r for r in rows if r["quantity"] == q]
            t = np.array([r["time"] for r in rr])
            a = np.array([r["tracker_um"] for r in rr])
            e = np.array([r["exact_um"] for r in rr])
            ln, = ax[1, c].plot(t, e - e[0], "-", lw=1)
            ax[1, c].plot(t, a - a[0], "o", ms=4, color=ln.get_color(), mfc="none",
                          label=q.replace("_um", ""))
        ax[1, c].set_xlabel("time (snapshot intervals)", fontsize=8)
        ax[1, c].set_ylabel("change since t = 0 (um)", fontsize=8)
        if name == "voronoi_indep":
            ax[1, c].set_title("face mean displacement (circles) vs c t (lines)", fontsize=9)
            continue                                   # 25 faces: no legend
        ax[1, c].legend(fontsize=6, ncol=2 if name == "voronoi" else 1)
        ax[1, c].set_title("tracker (circles) vs exact (lines)", fontsize=9)
    fig.suptitle("T1 front tracker: mid-z slice of the fine labels at t = 5 (colours) over the "
                 "boundaries at t = 0 (black), and the exact solutions", fontsize=11)
    fig.savefig(path, dpi=75)


if __name__ == "__main__":
    main()
