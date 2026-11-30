"""T1v: verification of the T1 front tracker.

Tasks (each a few seconds to about a minute, run on up to --jobs cores):

  sphere, cylinder, tricrystal   closed forms against mesh size and time step
  four_flow, voronoi_pd          flow map / moving power diagram against mesh and time step
  four_curv, voronoi_curv        equal-energy curvature flow: junction angles, MacPherson-
                                 Srolovitz, self-convergence, label volumes
  herring                        tricrystal with unequal energies and mobilities
  driven                         Voronoi cluster under M gamma kappa + c_ij, random c_ij
                                 (N37 follow-up), written as groundtruth and scored

    uv run --group dev python -W ignore scripts/boundary_motion/t1v/run_t1v.py --out runs/t1v

Writes the driven cluster as groundtruth under <out>/voronoi_driven and the slim
t1v_*.csv, t1v_gate.json and t1v_*.png into --results (default docs/boundary_motion/results,
the committed copy). Runtimes go to stdout only.
"""
from __future__ import annotations

import argparse
import csv
import json
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from ggm.motion.fronttrack import geometries as G
from ggm.motion.fronttrack import laws as L
from ggm.motion.fronttrack import measure as Ms
from ggm.motion.fronttrack import run
from ggm.motion.fronttrack.labels import rasterize

UM = 1e-3
REPO = Path(__file__).resolve().parents[3]
TIMES = np.arange(6.0)
TASKS = ("sphere", "cylinder", "tricrystal", "four_flow", "voronoi_pd", "four_curv",
         "voronoi_curv", "herring", "driven")
MG_FOUR = 400 * UM * UM        # M gamma, um^2 per interval
MG_VOR = 200 * UM * UM
MG_DRIVEN = 100 * UM * UM
C_DRIVEN = 4 * UM
# Four step sizes (three halvings): the first halving from the default step is not yet in
# the asymptotic range (sphere and cylinder ratios ~1.7 there, ~2.0 after), so time-step
# orders are taken from the last two halvings only (see orders()).
DT_FACTORS = (1.0, 0.5, 0.25, 0.125)
ANGLE_TOL, MS_TOL, POS_TOL, VOL_TOL, ORDER_MIN = 2.0, 0.01, 0.01, 1e-3, 0.9


# ---------------------------------------------------------------- helpers
def stepped(net, factor=1.0, **kw):
    """Run over TIMES with every step-size control scaled by `factor`."""
    return run(net, TIMES, cfl_curv=0.2 * factor, cfl_adv=0.1 * factor,
               min_substeps=int(round(20 / factor)), **kw)


def conv_row(geometry, study, edge, factor, snaps, quantity, err, scale, ref="exact", **kw):
    return dict(geometry=geometry, study=study, edge_um=round(edge / UM, 3), dt_factor=factor,
                steps=sum(s.steps for s in snaps), quantity=quantity, reference=ref,
                error_um=float(f"{abs(err) / UM:.4e}"), scale_um=round(scale / UM, 4),
                rel_error=float(f"{abs(err) / scale:.3e}"),
                min_quality=round(min(s.info["min_quality"] for s in snaps), 3), **kw)


def cum_disp(snaps):
    return np.sum([s.face_displacement for s in snaps[1:]], axis=0)


def rms(x):
    return float(np.sqrt(np.mean(np.square(x))))


def label_volume_err(net, snap, spacing=0.8 * UM):
    """Max relative difference between fine-label grain volumes and the mesh volumes."""
    lab, sp, _, info = rasterize(snap.X, net.tris, net.tri_face, net.pairs, net.lo, net.hi,
                                 spacing)
    vl = np.bincount(lab.ravel(), minlength=int(net.grain_ids.max()) + 1)[net.grain_ids]
    vl = vl * float(np.prod(sp))
    return float(np.abs(vl / snap.grain_volume - 1).max()), int(info["chain_breaks"])


def closure(net, snaps):
    box = float(np.prod(net.hi - net.lo))
    return max(abs(float(s.grain_volume.sum()) / box - 1) for s in snaps)


def angle_rows(case, net, snaps, edge, expected=None, from_state=0):
    """One row per state: deviation of the dihedral angles from `expected` (per grain; 120
    when None): worst triple-line mean, RMS and max over all points, first-row RMS."""
    rows = []
    for s in snaps[from_state:]:
        ja = Ms.junction_angles(net, s.X)
        exp = 120.0 if expected is None else np.array([expected[int(g)] for g in ja["grain"]])
        dev, dev1 = ja["angle"] - exp, ja["angle_row1"] - exp
        key = ja["chain"] * 1000 + ja["grain"]
        line = np.array([dev[key == u].mean() for u in np.unique(key)])
        mw = Ms.mean_width(net, s.X)
        rows.append(dict(
            case=case, edge_um=round(edge / UM, 2), time=s.time, steps=s.steps,
            n_lines=len(np.unique(ja["chain"])), n_points=len(dev) // 3,
            line_mean_dev_max_deg=round(float(np.abs(line).max()), 3),
            point_rms_dev_deg=round(rms(dev), 3),
            point_max_dev_deg=round(float(np.abs(dev).max()), 3),
            row1_rms_dev_deg=round(rms(dev1), 3),
            wall_contact_rms_dev_deg=round(float(mw["wall_angle_dev"].max()), 3),
            min_quality=round(s.info["min_quality"], 3),
            min_altitude_um=round(s.info["min_altitude_mm"] / UM, 3)))
    return rows


def ms_rows(case, net, snaps, edge, m_gamma):
    """One row per grain and state (from state 1): tracker dV/dt against
    -2 pi M gamma (L - E / 6), and the volume change over the interval against the
    trapezoid of that rate."""
    rows, prev = [], None
    for s in snaps:
        r = Ms.ms_rate(net, s.X, m_gamma)
        if s.index >= 1:
            for q, g in enumerate(net.grain_ids):
                d = dict(case=case, edge_um=round(edge / UM, 2), time=s.time, grain=int(g),
                         L_um=round(r["two_pi_L"][q] / (2 * np.pi) / UM, 3),
                         E_um=round(r["E"][q] / UM, 3),
                         tracker_rate_um3=round(s.grain_rate[q] / UM ** 3, 2),
                         ms_rate_um3=round(r["ms_rate"][q] / UM ** 3, 2),
                         faces_only_rate_um3=round(r["curv_rate"][q] / UM ** 3, 2),
                         rel_err=float(
                             f"{(s.grain_rate[q] - r['ms_rate'][q]) / r['scale'][q]:.3e}"),
                         interval_rel_err="")
                if prev is not None:
                    ps, pr = prev
                    dv = s.grain_volume[q] - ps.grain_volume[q]
                    pred = 0.5 * (pr["ms_rate"][q] + r["ms_rate"][q]) * (s.time - ps.time)
                    d["interval_rel_err"] = float(
                        f"{(dv - pred) / (r['scale'][q] * (s.time - ps.time)):.3e}")
                rows.append(d)
            prev = (s, r)
    return rows


def per_grain_loo(pairs, v, seeds):
    """Leave one face out: fit one rate per grain to the other faces,
    v_ij = (w_i - w_j) / (2 d_ij) (the law of the compatible cluster, D-N37), and predict
    the face left out. Returns the prediction errors."""
    ids = np.unique(pairs)
    col = np.searchsorted(ids, pairs)
    d = np.linalg.norm(seeds[pairs[:, 0] - 1] - seeds[pairs[:, 1] - 1], axis=1)
    A = np.zeros((len(pairs), len(ids)))
    A[np.arange(len(pairs)), col[:, 0]] = 1 / (2 * d)
    A[np.arange(len(pairs)), col[:, 1]] = -1 / (2 * d)
    out = np.empty(len(pairs))
    for f in range(len(pairs)):
        keep = np.arange(len(pairs)) != f
        w = np.linalg.lstsq(A[keep], v[keep], rcond=None)[0]
        out[f] = A[f] @ w - v[f]
    return out


# ---------------------------------------------------------------- tasks
def task_sphere(out):
    conv = []

    def one(level, factor, study):
        net = G.sphere(level=level)
        m = net.meta
        snaps = stepped(net, factor)
        r = np.linalg.norm(snaps[-1].X - np.array(m["center"]), axis=1).mean()
        ex = np.sqrt(m["radius0"] ** 2 - 4 * m["M_gamma"] * 5.0)
        conv.append(conv_row("sphere", study, m["mesh_edge_mm"], factor, snaps, "radius",
                             r - ex, ex, value_um=r / UM))
    for level in (2, 3, 4):
        one(level, 1.0, "mesh")
    for f in DT_FACTORS[1:]:
        one(3, f, "dt")
    return dict(conv=conv)


def task_cylinder(out):
    conv = []

    def one(edge, factor, study):
        net = G.cylinder(edge=edge, depth=4 * edge)
        m = net.meta
        snaps = stepped(net, factor)
        X = snaps[-1].X
        r = np.hypot(X[:, 1] - m["center_yx"][0], X[:, 2] - m["center_yx"][1]).mean()
        ex = G.cylinder_radius(5.0, m["radius0"], m["M_gamma"], m["c"])
        conv.append(conv_row("cylinder", study, m["mesh_edge_mm"], factor, snaps, "radius",
                             r - ex, ex, value_um=r / UM))
    for edge in (12 * UM, 6 * UM, 3 * UM):
        one(edge, 1.0, "mesh")
    for f in DT_FACTORS[1:]:
        one(6 * UM, f, "dt")
    return dict(conv=conv)


def _tri_run(edge, factor, **kw):
    net = G.tricrystal(edge=edge, depth=4 * edge, **kw)
    snaps = stepped(net, factor)
    _, chain = net.chains()[0]
    y = np.array([s.X[chain, 1].mean() for s in snaps])
    return net, snaps, y


def task_tricrystal(out):
    conv, ang = [], []

    def one(edge, factor, study):
        net, snaps, y = _tri_run(edge, factor)
        m = net.meta
        ex = m["y_triple0"] + m["speed"] * 5.0
        conv.append(conv_row("tricrystal", study, m["mesh_edge_mm"], factor, snaps,
                             "triple_line_y", y[-1] - ex, m["speed"] * 5.0,
                             value_um=y[-1] / UM))
        if study == "mesh":
            ang.extend(angle_rows("tricrystal", net, snaps, m["mesh_edge_mm"]))
    for edge in (10 * UM, 5 * UM, 2.5 * UM):
        one(edge, 1.0, "mesh")
    for f in DT_FACTORS[1:]:
        one(10 * UM, f, "dt")
    return dict(conv=conv, angles=ang)


def task_herring(out):
    """Tricrystal with gamma(1-2) = 1.2 gamma(arms) and half the mobility on 1-2: exact
    travelling wave with dihedral angles 126.87, 126.87, 106.26 degrees. Also started from
    the equal-energy profile, to watch the junction find the balance."""
    conv, ang, rows = [], [], []
    kw = dict(gamma_v=1.2, m_v_ratio=0.5)
    for edge in (10 * UM, 5 * UM):
        net, snaps, y = _tri_run(edge, 1.0, **kw)
        m = net.meta
        h = Ms.herring_angles(*[l.gamma for l in net.laws])     # opposite 1-2, 1-3, 2-3
        exp = {3: h[0], 2: h[1], 1: h[2]}
        ex = m["y_triple0"] + m["speed"] * 5.0
        conv.append(conv_row("tricrystal_herring", "mesh", m["mesh_edge_mm"], 1.0, snaps,
                             "triple_line_y", y[-1] - ex, m["speed"] * 5.0,
                             value_um=y[-1] / UM))
        ang.extend(angle_rows("tricrystal_herring", net, snaps, m["mesh_edge_mm"], exp))
        if edge == 5 * UM:
            ja = Ms.junction_angles(net, snaps[-1].X)
            for g in (1, 2, 3):
                rows.append(dict(case="tricrystal_herring", grain=g, time=5.0,
                                 angle_deg=round(float(ja["angle"][ja["grain"] == g].mean()), 3),
                                 expected_deg=round(float(exp[g]), 3)))
    net, snaps, y = _tri_run(5 * UM, 1.0, profile_gamma_v=1.0, **kw)
    m = net.meta
    ang.extend(angle_rows("tricrystal_herring_relax", net, snaps, m["mesh_edge_mm"], exp,
                          from_state=1))
    for s, a, b in zip(snaps[1:], y[1:], y[:-1]):
        ja = Ms.junction_angles(net, s.X)
        for g in (1, 2, 3):
            rows.append(dict(case="tricrystal_herring_relax", grain=g, time=s.time,
                             angle_deg=round(float(ja["angle"][ja["grain"] == g].mean()), 3),
                             expected_deg=round(float(exp[g]), 3),
                             line_speed_um=round((a - b) / UM, 4),
                             steady_speed_um=round(m["speed"] / UM, 4)))
    return dict(conv=conv, angles=ang, herring=rows)


def _plane_dist(P, pairs_of_vertex, seeds, w):
    i, j = pairs_of_vertex[:, 0] - 1, pairs_of_vertex[:, 1] - 1
    d = np.linalg.norm(seeds[i] - seeds[j], axis=1)
    return (((P - seeds[i]) ** 2).sum(1) - w[i] - ((P - seeds[j]) ** 2).sum(1) + w[j]) / (2 * d)


def task_four_flow(out):
    conv = []

    def one(edge, factor, study):
        net = G.four_grains(edge=edge)
        ex = net.exact
        snaps = stepped(net, factor)
        s = snaps[-1]
        back = ex["flow"](s.X[net.corner_v], -5.0)
        dist = _plane_dist(back, net.pairs[net.corner_f], ex["seeds"], ex["weights"])
        scale = rms(cum_disp(snaps))
        q = s.X[net.quad_points[0]]
        qe = ex["flow"](np.array(net.meta["quad_point0"]), 5.0)
        travel = float(np.linalg.norm(qe - np.array(net.meta["quad_point0"])))
        e = net.meta["mesh_edge_mm"]
        if study == "mesh":          # the surface error is a mesh error; the point is not
            conv.append(conv_row("four_grains_flow", study, e, factor, snaps, "surface_rms",
                                 rms(dist), scale))
            conv.append(conv_row("four_grains_flow", study, e, factor, snaps, "surface_max",
                                 np.abs(dist).max(), scale))
        conv.append(conv_row("four_grains_flow", study, e, factor, snaps, "quad_point",
                             np.linalg.norm(q - qe), travel))
    for edge in (16 * UM, 8 * UM, 4 * UM):
        one(edge, 1.0, "mesh")
    for f in DT_FACTORS[1:]:
        one(8 * UM, f, "dt")
    return dict(conv=conv)


def task_voronoi_pd(out):
    conv, loo = [], None

    def one(edge, factor, study):
        nonlocal loo
        net = G.voronoi(edge=edge)
        ex = net.exact
        snaps = stepped(net, factor)
        dist = _plane_dist(snaps[-1].X[net.corner_v], net.pairs[net.corner_f], ex["seeds"],
                           ex["rate"] * 5.0)
        d = cum_disp(snaps)
        conv.append(conv_row("voronoi_power", study, net.meta["mesh_edge_mm"], factor, snaps,
                             "surface_max", np.abs(dist).max(), float(np.abs(d).max())))
        if loo is None:
            loo = per_grain_loo(net.pairs, d / 5.0, ex["seeds"])
    for edge in (16 * UM, 8 * UM):
        one(edge, 1.0, "mesh")
    one(16 * UM, 0.5, "dt")
    return dict(conv=conv, loo_compatible_um=(loo / UM).tolist())


def _curv_task(name, build, m_gamma, edges, dt_edge, fine_check=True):
    """Curvature flow without an exact solution: junction angles, MacPherson-Srolovitz,
    self-convergence of the cumulative face displacement, label volumes."""
    conv, ang, ms, vol, disp = [], [], [], {}, {}
    for edge in edges:
        net = build(edge)
        snaps = stepped(net)
        disp[edge] = (cum_disp(snaps), snaps, net.meta["mesh_edge_mm"])
        ang.extend(angle_rows(name, net, snaps, net.meta["mesh_edge_mm"], from_state=1))
        ms.extend(ms_rows(name, net, snaps, net.meta["mesh_edge_mm"], m_gamma))
        if edge == edges[-1]:
            pairs = net.pairs.tolist()
            vol = dict(sum_vs_box=closure(net, snaps), outside_box=bool(
                (snaps[-1].X < net.lo - 1e-12).any() or (snaps[-1].X > net.hi + 1e-12).any()))
            if fine_check:
                e0, b0 = label_volume_err(net, snaps[0])
                e1, b1 = label_volume_err(net, snaps[-1])
                vol.update(label_vs_mesh_first=e0, label_vs_mesh_last=e1,
                           label_chain_breaks=b0 + b1)
    ref, _, _ = disp[edges[-1]]
    scale = rms(ref)
    for a, b in zip(edges[:-1], edges[1:]):
        conv.append(conv_row(name, "mesh", disp[a][2], 1.0, disp[a][1], "face_disp_rms",
                             rms(disp[a][0] - disp[b][0]), scale, ref="next finer mesh"))
    d1 = disp[dt_edge]
    prev = d1
    for f in DT_FACTORS[1:]:
        net = build(dt_edge)
        snaps = stepped(net, f)
        cur = (cum_disp(snaps), snaps, net.meta["mesh_edge_mm"])
        conv.append(conv_row(name, "dt", prev[2], 2 * f, prev[1], "face_disp_rms",
                             rms(prev[0] - cur[0]), scale, ref="half the step"))
        prev = cur
    faces = [dict(case=name, grain_i=p[0], grain_j=p[1],
                  **{f"disp_um_edge{round(e / UM)}": round(disp[e][0][k] / UM, 4)
                     for e in edges}) for k, p in enumerate(pairs)]
    return dict(conv=conv, angles=ang, ms=ms, volume={name: vol}, faces=faces)


def task_four_curv(out):
    return _curv_task("four_grains_curvature",
                      lambda e: G.four_grains(edge=e, law=L.curvature(1.0, MG_FOUR)),
                      MG_FOUR, (16 * UM, 8 * UM, 4 * UM), 8 * UM)


def task_voronoi_curv(out):
    return _curv_task("voronoi_curvature",
                      lambda e: G.voronoi_curvature(m_gamma=MG_VOR, edge=e),
                      MG_VOR, (16 * UM, 8 * UM, 4 * UM), 8 * UM)


def task_driven(out):
    """N37 follow-up: the cluster under M gamma kappa + c_ij with random c_ij, at 8 and 4 um
    edges; the 4 um run is written as groundtruth and passed through the bed checks."""
    from ggm.motion.estimators import d1_swept_volume
    from ggm.motion.evaluate import evaluate
    from ggm.motion.fronttrack import write_run
    from ggm.motion.groundtruth import load_state
    from ggm.motion.vexp import VirtualExperiment
    name = "voronoi_driven"
    res, ang, per_state = {}, [], []
    for edge in (8 * UM, 4 * UM):
        net = G.voronoi_curvature(m_gamma=MG_DRIVEN, c_max=C_DRIVEN, edge=edge)
        snaps = stepped(net)
        res[edge] = (net, snaps)
        ang.extend(angle_rows(name, net, snaps, net.meta["mesh_edge_mm"], from_state=1))
    net, snaps = res[4 * UM]
    seeds = np.array(net.meta["seeds"])
    c = np.array(net.meta["c"])
    d8, d4 = cum_disp(res[8 * UM][1]), cum_disp(snaps)
    loo = per_grain_loo(net.pairs, d4 / 5.0, seeds)
    a0 = snaps[0].face_area
    faces = [dict(grain_i=int(p[0]), grain_j=int(p[1]), c_um=round(c[k] / UM, 4),
                  mean_disp_um_edge8=round(d8[k] / 5 / UM, 4),
                  mean_disp_um_edge4=round(d4[k] / 5 / UM, 4),
                  mean_kappa_per_mm=round(float(np.mean([s.face_curvature[k]
                                                         for s in snaps[1:]])), 3),
                  area_ratio_end=round(float(snaps[-1].face_area[k] / a0[k]), 3),
                  per_grain_loo_err_um=round(loo[k] / UM, 4))
             for k, p in enumerate(net.pairs)]
    # groundtruth and the bed checks of the T1 gate
    states = write_run(net, snaps, Path(out) / name)
    states = [load_state(Path(out) / name / s.state_id) for s in states]     # validates
    vol_err, breaks = 0.0, []
    for st in states:
        lab = st.fine.labels
        vl = np.bincount(lab.ravel(), minlength=int(st.grains.grain_id.max()) + 1)
        vl = vl[st.grains.grain_id] * float(np.prod(st.fine.spacing))
        vol_err = max(vol_err, float(np.abs(vl / st.grains.volume - 1).max()))
        fine = json.loads(st.notes)["fine"]
        breaks.append(int(fine["chain_breaks"] + fine.get("region_conflicts", 0)))
    ve = VirtualExperiment.covering(net.lo, net.hi, 4 * UM, sampling="centre")
    vols = [ve.run(st) for st in states]
    d1 = {}
    for area in ("naive", "crofton"):
        runs = [(states[k], d1_swept_volume(vols[k - 1], vols[k], area=area))
                for k in range(1, len(states))]
        r, _ = evaluate(runs, voxel_um=4.0, n_boot=200, seed=1,
                        label=f"T1v {name}, h 4 um, D1-{area}")
        d1[area] = r
    for s in snaps:
        per_state.append(dict(time=s.time, steps=s.steps,
                              min_quality=round(s.info["min_quality"], 3),
                              min_altitude_um=round(s.info["min_altitude_mm"] / UM, 3),
                              min_face_area_um2=round(float(s.face_area.min()) / UM ** 2, 1),
                              label_chain_breaks=breaks[s.index]))
    fd = d1["naive"]
    summary = dict(
        mesh_edge_um=round(net.meta["mesh_edge_mm"] / UM, 2), triangles=len(net.tris),
        M_gamma_um2=MG_DRIVEN / UM ** 2, c_max_um=C_DRIVEN / UM, states=len(states),
        steps=sum(s.steps for s in snaps), states_validate_and_reload=True,
        label_chain_breaks=int(sum(breaks)), label_vs_mesh_volume_max_rel=vol_err,
        sum_vs_box=closure(net, snaps),
        faces_matched=fd["n_faces_matched"], faces_truth=fd["n_faces_truth"],
        d1_naive_rms_um=round(fd["face_displacement"]["rms_um"], 3),
        d1_crofton_rms_um=round(d1["crofton"]["face_displacement"]["rms_um"], 3),
        face_disp_rms_um_per_interval=round(rms(d4 / 5) / UM, 3),
        face_disp_max_um_per_interval=round(float(np.abs(
            np.array([s.face_displacement for s in snaps[1:]])).max()) / UM, 3),
        disp_8um_vs_4um_rms_um=round(rms(d8 - d4) / UM, 4),
        disp_8um_vs_4um_rel=round(rms(d8 - d4) / rms(d4), 5),
        disp_vs_ct_rms_um_per_interval=round(rms(d4 / 5 - c) / UM, 3),
        disp_vs_ct_max_um_per_interval=round(float(np.abs(d4 / 5 - c).max()) / UM, 3),
        corr_disp_c=round(float(np.corrcoef(d4, c)[0, 1]), 3),
        per_grain_loo_rms_um=round(rms(loo) / UM, 3),
        per_grain_loo_rel=round(rms(loo) / rms(d4 / 5), 3),
        min_quality=min(p["min_quality"] for p in per_state),
        min_area_ratio=min(f["area_ratio_end"] for f in faces))
    # mid-z slice of the labels for the plot
    f0, f1 = states[0].fine, states[-1].fine
    iz = f0.labels.shape[0] // 2
    np.savez_compressed(Path(out) / "driven_slices.npz", first=f0.labels[iz],
                        last=f1.labels[iz], spacing=f0.spacing[1])
    return dict(angles=ang, driven_faces=faces, driven_states=per_state, driven=summary)


def task_driven_draws(out):
    """Which draws of c_ij keep every face alive for 5 intervals (8 um edges)?"""
    rows = []
    for seed in range(16):
        net = G.voronoi_curvature(m_gamma=MG_DRIVEN, c_max=C_DRIVEN, speed_seed=seed,
                                  edge=8 * UM)
        a0 = np.bincount(net.tri_face, net.geometry(net.X).area)
        try:
            snaps = run(net, TIMES, max_steps=1500)
        except RuntimeError:
            rows.append(dict(speed_seed=seed, finished=False))
            continue
        _, br = label_volume_err(net, snaps[-1], 1.6 * UM)
        rows.append(dict(speed_seed=seed, finished=True, steps=sum(s.steps for s in snaps),
                         min_quality=round(min(s.info["min_quality"] for s in snaps), 3),
                         min_area_ratio=round(float((snaps[-1].face_area / a0).min()), 3),
                         label_chain_breaks=br))
    return dict(driven_draws=rows)


FUNCS = dict(sphere=task_sphere, cylinder=task_cylinder, tricrystal=task_tricrystal,
             four_flow=task_four_flow, voronoi_pd=task_voronoi_pd, four_curv=task_four_curv,
             voronoi_curv=task_voronoi_curv, herring=task_herring, driven=task_driven,
             driven_draws=task_driven_draws)


def _call(args):
    name, out = args
    t0 = time.perf_counter()
    res = FUNCS[name](out)
    return name, res, time.perf_counter() - t0


# ---------------------------------------------------------------- orders and gate
def orders(conv):
    """Observed order per (geometry, study, quantity). `exact` marks errors at round-off.

    Mesh study: least-squares slope of log error against log mesh edge.
    Time-step study (step factors 1, 1/2, 1/4, 1/8): order from the LAST TWO HALVINGS only,
    p = log2(d_{n-1} / d_n), so that it is measured in the asymptotic range (the first
    halving from the default step is pre-asymptotic). d_k is
      - the change of the value on the k-th halving, when the run records a scalar value
        (the time-step error sits on top of a fixed mesh error, which cancels);
      - the difference to the half-step run, when that is the recorded error
        (reference "half the step");
      - otherwise the error against the exact solution (flow map quad point, whose
        time-step error dominates its mesh error at that mesh)."""
    out = []
    keys = sorted({(r["geometry"], r["study"], r["quantity"]) for r in conv})
    for g, st, q in keys:
        rr = [r for r in conv if (r["geometry"], r["study"], r["quantity"]) == (g, st, q)]
        if st == "dt":       # add the default-step run of the same mesh (exact references)
            base = [r for r in conv if (r["geometry"], r["quantity"]) == (g, q)
                    and r["study"] == "mesh" and r["edge_um"] == rr[0]["edge_um"]
                    and r["reference"] == "exact"]
            rr = sorted(base + rr, key=lambda r: -r["dt_factor"])
        x = np.array([r["edge_um"] if st == "mesh" else r["dt_factor"] for r in rr])
        e = np.array([r["error_um"] for r in rr])
        rel = np.array([r["rel_error"] for r in rr])
        row = dict(geometry=g, study=st, quantity=q, reference=rr[0]["reference"],
                   n=len(rr), error_um_coarsest=e[np.argmax(x)], error_um_finest=e[np.argmin(x)],
                   rel_error_finest=rel[np.argmin(x)], order="", note="")
        v = np.array([r.get("value_um", np.nan) for r in rr])
        if e.max() < 1e-6:
            row["note"] = "error below 1e-6 um at every resolution"
        elif st == "dt":
            if np.isfinite(v).all() and len(v) >= 3:
                d = np.abs(np.diff(v))
                what = "change of the value on halving the step"
            else:
                d = e
                what = ("difference to the half-step run" if rr[0]["reference"] ==
                        "half the step" else "error against the exact solution")
            row["note"] = f"{what}: " + ", ".join(f"{a:.2e}" for a in d) + " um"
            if len(d) >= 2 and d[-1] > 1e-9:
                row["order"] = round(float(np.log2(d[-2] / d[-1])), 2)
        elif len(rr) >= 2:
            row["order"] = round(float(np.polyfit(np.log(x), np.log(e), 1)[0]), 2)
        out.append(row)
    return out


def build_gate(R, ords):
    conv, ang, ms = R["conv"], R["angles"], R["ms"]

    def finest(geometry, quantity):
        rr = [r for r in conv if r["geometry"] == geometry and r["quantity"] == quantity
              and r["study"] == "mesh"]
        return min(rr, key=lambda r: r["edge_um"])
    closed = {f"{g}/{q}": finest(g, q)["rel_error"] for g, q in (
        ("sphere", "radius"), ("cylinder", "radius"), ("tricrystal", "triple_line_y"),
        ("four_grains_flow", "quad_point"), ("four_grains_flow", "surface_rms"),
        ("voronoi_power", "surface_max"))}

    def worst_angle(case):
        rr = [r for r in ang if r["case"] == case]
        e = min(r["edge_um"] for r in rr)
        rr = [r for r in rr if r["edge_um"] == e]
        return dict(mesh_edge_um=e,
                    line_mean_dev_max_deg=max(r["line_mean_dev_max_deg"] for r in rr),
                    point_rms_dev_deg=max(r["point_rms_dev_deg"] for r in rr),
                    point_max_dev_deg=max(r["point_max_dev_deg"] for r in rr))
    angles = {c: worst_angle(c) for c in ("tricrystal", "four_grains_curvature",
                                          "voronoi_curvature")}

    def worst_ms(case):
        rr = [r for r in ms if r["case"] == case]
        e = min(r["edge_um"] for r in rr)
        rr = [r for r in rr if r["edge_um"] == e]
        iv = [abs(r["interval_rel_err"]) for r in rr if r["interval_rel_err"] != ""]
        return dict(mesh_edge_um=e, grains=len({r["grain"] for r in rr}),
                    rate_max_rel_err=max(abs(r["rel_err"]) for r in rr),
                    interval_max_rel_err=max(iv))
    msr = {c: worst_ms(c) for c in ("four_grains_curvature", "voronoi_curvature")}
    ord_ok = {f"{o['geometry']}/{o['study']}/{o['quantity']}":
              (o["order"] if o["order"] != "" else o["note"]) for o in ords}
    # judged on RMS and point errors; the max-norm surface error is reported only
    def ord_pass(study):
        return all(o["order"] == "" or o["order"] >= ORDER_MIN for o in ords
                   if o["quantity"] != "surface_max" and o["study"] == study)
    vol = R["volume"]
    her = worst_angle("tricrystal_herring")
    her_rel = worst_angle("tricrystal_herring_relax")
    her_pos = finest("tricrystal_herring", "triple_line_y")["rel_error"]
    dr = R["driven"]
    quality = {}
    for r in conv:
        quality[r["geometry"]] = min(quality.get(r["geometry"], 1.0), r["min_quality"])
    for r in ang:
        quality[r["case"]] = min(quality.get(r["case"], 1.0), r["min_quality"])
    gate = {
        "item1_closed_form_rel_error_finest_mesh": closed,
        "item1_closed_forms_within_1pct": all(v < POS_TOL for v in closed.values()),
        "item1_junction_angles_deg_states_1_to_5": angles,
        "item1_angles_within_2deg": all(v["line_mean_dev_max_deg"] < ANGLE_TOL
                                        and v["point_rms_dev_deg"] < ANGLE_TOL
                                        for v in angles.values()),
        "item1_volume": vol,
        "item1_volume_within_0p1pct": all(
            v["sum_vs_box"] < VOL_TOL and v["label_vs_mesh_last"] < VOL_TOL
            and abs(v["label_vs_mesh_last"] - v["label_vs_mesh_first"]) < VOL_TOL
            and v["label_chain_breaks"] == 0 and not v["outside_box"] for v in vol.values()),
        "item1_orders": ord_ok,
        "item1_first_order_or_better_in_mesh_size": ord_pass("mesh"),
        "item1_first_order_or_better_in_time_step": ord_pass("dt"),
        "item1_time_step_orders_below_first": {
            f"{o['geometry']}/{o['quantity']}": dict(order=o["order"], note=o["note"])
            for o in ords if o["study"] == "dt" and o["order"] != ""
            and o["order"] < ORDER_MIN},
        "item2_macpherson_srolovitz": msr,
        "item2_tolerance_rel_to_2piMgamma_max_L_E6": MS_TOL,
        "item2_within_tolerance": all(v["rate_max_rel_err"] < MS_TOL
                                      and v["interval_max_rel_err"] < MS_TOL
                                      for v in msr.values()),
        "item3_herring": dict(steady=her, relaxing_from_equal_profile=her_rel,
                              triple_line_position_rel_err=her_pos,
                              angles=R["herring"]),
        "item3_herring_within_2deg_and_1pct": her["line_mean_dev_max_deg"] < ANGLE_TOL
        and her_pos < POS_TOL,
        "item4_voronoi_driven": dr,
        "item4_runs_5_intervals_without_folding": dr["states"] == 6
        and dr["label_chain_breaks"] == 0 and dr["faces_matched"] == dr["faces_truth"]
        and dr["label_vs_mesh_volume_max_rel"] < 0.01,
        "item5_min_triangle_quality": quality,
    }
    gate["gate_pass"] = all(v for k, v in gate.items() if isinstance(v, bool))
    return gate


# ---------------------------------------------------------------- plots
def plots(R, ords, res, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    conv, ang, ms = R["conv"], R["angles"], R["ms"]
    # ---- convergence
    fig, ax = plt.subplots(1, 2, figsize=(12.5, 4.8), constrained_layout=True)
    series = [("sphere", "radius", "sphere radius"), ("tricrystal", "triple_line_y",
              "tricrystal triple line"), ("tricrystal_herring", "triple_line_y",
              "tricrystal, unequal energies"), ("four_grains_flow", "surface_rms",
              "four grains (flow map), surface rms"), ("four_grains_curvature",
              "face_disp_rms", "four grains, curvature (vs next mesh)"),
              ("voronoi_curvature", "face_disp_rms", "Voronoi, curvature (vs next mesh)")]
    for g, q, lab in series:
        rr = sorted([r for r in conv if (r["geometry"], r["quantity"], r["study"])
                     == (g, q, "mesh")], key=lambda r: r["edge_um"])
        ax[0].loglog([r["edge_um"] for r in rr], [r["error_um"] for r in rr], "o-", label=lab)
    x = np.array([2.5, 24.0])
    ax[0].loglog(x, 2e-4 * x, "k:", lw=1, label="first order")
    ax[0].loglog(x, 2e-5 * x ** 2, "k--", lw=1, label="second order")
    ax[0].set_xlabel("mesh edge (um)")
    ax[0].set_ylabel("error after 5 intervals (um)")
    ax[0].set_title("mesh size (cylinder, Voronoi power diagram: round-off, not shown)")
    ax[0].legend(fontsize=7)
    for g, q, lab in (("sphere", "radius", "sphere radius"), ("cylinder", "radius",
                      "cylinder radius"), ("tricrystal", "triple_line_y",
                      "tricrystal triple line"), ("four_grains_flow", "quad_point",
                      "four grains (flow map), quadruple point")):
        rr = [r for r in conv if (r["geometry"], r["quantity"]) == (g, q)]
        dt = [r for r in rr if r["study"] == "dt"]
        base = [r for r in rr if r["study"] == "mesh" and r["edge_um"] == dt[0]["edge_um"]]
        v = [r["value_um"] for r in base + dt] if "value_um" in dt[0] else None
        f = [r["dt_factor"] for r in base + dt]
        if v is not None:
            ax[1].loglog(f[:-1], np.abs(np.diff(v)), "o-", label=lab + " (change on halving)")
        else:
            ax[1].loglog(f, [r["error_um"] for r in base + dt], "s-", label=lab + " (vs exact)")
    for g, lab in (("four_grains_curvature", "four grains, curvature"),
                   ("voronoi_curvature", "Voronoi, curvature")):
        rr = [r for r in conv if r["geometry"] == g and r["study"] == "dt"]
        ax[1].loglog([r["dt_factor"] for r in rr], [r["error_um"] for r in rr], "^-",
                     label=lab + ", face disp. (change on halving)")
    x = np.array([0.125, 1.0])
    ax[1].loglog(x, 1e-5 * x, "k:", lw=1, label="first order")
    ax[1].loglog(x, 1e-6 * x ** 2, "k--", lw=1, label="second order")
    ax[1].set_xlabel("time step relative to the default")
    ax[1].set_ylabel("error or change (um)")
    ax[1].set_title("time step")
    ax[1].legend(fontsize=7)
    fig.suptitle("T1v: convergence of the front tracker in mesh size and time step")
    fig.savefig(res / "t1v_convergence.png", dpi=80)
    plt.close(fig)
    # ---- junctions and MacPherson-Srolovitz
    fig, ax = plt.subplots(1, 3, figsize=(16, 4.8), constrained_layout=True)
    cases = ("tricrystal", "tricrystal_herring", "tricrystal_herring_relax",
             "four_grains_curvature", "voronoi_curvature", "voronoi_driven")
    for c in cases:
        rr = [r for r in ang if r["case"] == c]
        e = min(r["edge_um"] for r in rr)
        rr = [r for r in rr if r["edge_um"] == e]
        ln, = ax[0].plot([r["time"] for r in rr], [r["point_rms_dev_deg"] for r in rr], "o-",
                         label=f"{c} ({e:g} um)")
        ax[0].plot([r["time"] for r in rr], [r["line_mean_dev_max_deg"] for r in rr], "x--",
                   color=ln.get_color())
    ax[0].axhline(ANGLE_TOL, color="k", lw=0.8, ls=":")
    ax[0].set_yscale("log")
    ax[0].set_xlabel("time (intervals)")
    ax[0].set_ylabel("deviation from the equilibrium dihedral angle (deg)")
    ax[0].set_title("circles: RMS over all triple-line points; crosses: worst line mean")
    ax[0].legend(fontsize=7)
    for c in ("tricrystal", "four_grains_curvature", "voronoi_curvature", "voronoi_driven"):
        rr = [r for r in ang if r["case"] == c]
        es = sorted({r["edge_um"] for r in rr})
        ax[1].loglog(es, [max(r["point_rms_dev_deg"] for r in rr if r["edge_um"] == e)
                          for e in es], "o-", label=c + ", at the line (fit)")
        ax[1].loglog(es, [max(r["row1_rms_dev_deg"] for r in rr if r["edge_um"] == e)
                          for e in es], "s:", label=c + ", first row of triangles")
    ax[1].set_xlabel("mesh edge (um)")
    ax[1].set_ylabel("RMS deviation from 120 deg, worst state (deg)")
    ax[1].set_title("junction angle against mesh size")
    ax[1].legend(fontsize=6)
    for c, mk in (("four_grains_curvature", "s"), ("voronoi_curvature", "o")):
        rr = [r for r in ms if r["case"] == c]
        e = min(r["edge_um"] for r in rr)
        rr = [r for r in rr if r["edge_um"] == e]
        ax[2].plot([r["ms_rate_um3"] for r in rr], [r["tracker_rate_um3"] for r in rr], mk,
                   mfc="none", label=f"{c} ({e:g} um), -2 pi M gamma (L - E/6)")
        ax[2].plot([r["faces_only_rate_um3"] for r in rr], [r["tracker_rate_um3"] for r in rr],
                   ".", color="0.6", ms=4)
    lim = ax[2].get_xlim()
    ax[2].plot(lim, lim, "k-", lw=0.6)
    ax[2].set_xlabel("MacPherson-Srolovitz dV/dt from L and E on the mesh (um^3 per interval)")
    ax[2].set_ylabel("tracker dV/dt (um^3 per interval)")
    ax[2].set_title("per grain and state; grey dots: faces alone (no junction or wall terms)")
    ax[2].legend(fontsize=7)
    fig.suptitle("T1v: junction angles and MacPherson-Srolovitz under curvature flow")
    fig.savefig(res / "t1v_junctions.png", dpi=80)
    plt.close(fig)
    # ---- driven cluster
    from matplotlib.colors import ListedColormap
    fig, ax = plt.subplots(1, 4, figsize=(18, 4.6), constrained_layout=True)
    sl = np.load(Path(out) / "driven_slices.npz")
    a0, a1, sp = sl["first"], sl["last"], float(sl["spacing"]) / UM
    ext = [0, a0.shape[1] * sp, 0, a0.shape[0] * sp]
    ax[0].imshow(a1, origin="lower", extent=ext, cmap=ListedColormap(plt.get_cmap("tab10").colors),
                 vmin=0.5, vmax=10.5, interpolation="nearest", alpha=0.75)
    edge = np.zeros(a0.shape, bool)
    edge[1:] |= a0[1:] != a0[:-1]
    edge[:, 1:] |= a0[:, 1:] != a0[:, :-1]
    yy, xx = np.nonzero(edge)
    ax[0].plot((xx + 0.5) * sp, (yy + 0.5) * sp, ",", color="k")
    ax[0].set_title("mid-z labels at t = 5 over boundaries at t = 0")
    ax[0].set_xlabel("x (um)")
    ax[0].set_ylabel("y (um)")
    fc = R["driven_faces"]
    c = np.array([f["c_um"] for f in fc])
    d = np.array([f["mean_disp_um_edge4"] for f in fc])
    d8 = np.array([f["mean_disp_um_edge8"] for f in fc])
    ax[1].plot(c, d, "o", label="4 um mesh")
    ax[1].plot(c, d8, "x", label="8 um mesh")
    ax[1].plot([-4, 4], [-4, 4], "k-", lw=0.6)
    ax[1].set_xlabel("prescribed c_ij (um per interval)")
    ax[1].set_ylabel("face mean displacement (um per interval)")
    ax[1].set_title("25 faces: curvature and junctions move them off c")
    ax[1].legend(fontsize=8)
    loo_c = np.abs(np.array(R["loo_compatible_um"]))
    loo_d = np.abs(np.array([f["per_grain_loo_err_um"] for f in fc]))
    ax[2].semilogy(np.sort(loo_d), "o", label="driven (M gamma kappa + c_ij)")
    ax[2].semilogy(np.sort(np.maximum(loo_c, 1e-17)), "s", label="compatible cluster of the bed")
    ax[2].set_xlabel("face (sorted)")
    ax[2].set_ylabel("|error| of a per-grain law fitted to the other 24 faces (um per interval)")
    ax[2].set_title("leave-one-face-out test of the 8-number law (N37)")
    ax[2].legend(fontsize=8)
    st = R["driven_states"]
    ax[3].plot([s["time"] for s in st], [s["min_quality"] for s in st], "o-",
               label="min triangle quality")
    ax[3].set_xlabel("time (intervals)")
    ax[3].set_ylabel("min triangle quality")
    ax[3].set_ylim(0, 0.7)
    tw = ax[3].twinx()
    tw.plot([s["time"] for s in st[1:]], [s["steps"] for s in st[1:]], "s--", color="C1")
    tw.set_ylabel("steps per interval (squares)")
    ax[3].set_title("4 um mesh; label chain breaks: "
                    + str(sum(s["label_chain_breaks"] for s in st)))
    fig.suptitle("T1v item 4: Voronoi cluster under v = M gamma kappa + c_ij with independent "
                 "random c_ij")
    fig.savefig(res / "t1v_driven.png", dpi=80)
    plt.close(fig)


def write_csv(path, rows):
    keys = []
    for r in rows:
        keys += [k for k in r if k not in keys]
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys, restval="")
        w.writeheader()
        w.writerows(rows)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="runs/t1v")
    ap.add_argument("--only", default=",".join(TASKS),
                    help="comma-separated tasks; add driven_draws for the survey of c_ij draws")
    ap.add_argument("--jobs", type=int, default=3)
    ap.add_argument("--results", default=str(REPO / "docs/boundary_motion/results"),
                    help="folder for the slim CSVs, gate JSON and plots (default: the "
                         "committed docs/boundary_motion/results)")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    names = [n for n in args.only.split(",") if n in FUNCS]
    order = sorted(names, key=lambda n: -dict(voronoi_curv=9, four_curv=8, driven=7,
                                              tricrystal=5).get(n, 0))
    R: dict = dict(conv=[], angles=[], ms=[], volume={}, faces=[], herring=[])
    took = {}
    with ProcessPoolExecutor(max_workers=max(1, args.jobs)) as ex:
        results = {name: (res, dt) for name, res, dt in ex.map(_call, [(n, str(out))
                                                                         for n in order])}
    for name in names:                       # fixed order, whatever finished first
        res, took[name] = results[name]
        for k, v in res.items():
            if isinstance(v, list) and k in R:
                R[k].extend(v)
            elif isinstance(v, dict) and k in R:
                R[k].update(v)
            else:
                R[k] = v
    print("seconds per task:", {k: round(v, 1) for k, v in took.items()})
    res = Path(args.results)
    res.mkdir(parents=True, exist_ok=True)
    if "driven_draws" in names:
        write_csv(res / "t1v_driven_draws.csv", R["driven_draws"])
    if not set(TASKS) <= set(names):
        (out / "partial.json").write_text(json.dumps(R, indent=1, default=float))
        print("partial run: raw rows in", out / "partial.json")
        return
    ords = orders(R["conv"])
    write_csv(res / "t1v_convergence.csv", R["conv"])
    write_csv(res / "t1v_orders.csv", ords)
    write_csv(res / "t1v_junctions.csv", R["angles"])
    write_csv(res / "t1v_ms.csv", R["ms"])
    write_csv(res / "t1v_curvature_faces.csv", R["faces"])
    write_csv(res / "t1v_driven_faces.csv", R["driven_faces"])
    write_csv(res / "t1v_driven_states.csv", R["driven_states"])
    gate = build_gate(R, ords)
    (res / "t1v_gate.json").write_text(json.dumps(gate, indent=1, default=float) + "\n")
    plots(R, ords, res, out)
    print(json.dumps(gate, indent=1, default=float))


if __name__ == "__main__":
    main()
