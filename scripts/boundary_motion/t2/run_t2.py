"""T2: threshold-dynamics simulator, its G-sim checks and the groundtruth runs.

    uv run --group dev python scripts/boundary_motion/t2/run_t2.py all

Sub-commands (each writes slim CSVs under --results; states go to --runs, not committed):

    spheres   shrinking sphere against R^2 = R0^2 - 4 m t, one and two kernels
    herring   three grains meeting on a line: dihedral angles against Herring's relation
    iso       one mobility, one energy: MacPherson-Srolovitz, junction angles, growth law,
              size distribution, volume ledger, v against m kappa
    aniso     property model t2_property_model.json: face velocities against the assigned
              mobilities, vanish events, virtual experiment + D1 + evaluator on the states
    refine    the same structure on grids of 64 to 256 voxels per 128 um: error of the face
              displacement, velocity, curvature and area groundtruth
    plots     figures from the CSVs
    gate      t2_gate.json from the CSVs
    all       everything above, in that order

No wall-clock times are written to the results; they are printed.
"""
from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np

from ggm.motion.fronttrack.measure import herring_angles
from ggm.motion.t2 import measure as M
from ggm.motion.t2.run import Run, RunConfig
from ggm.motion.t2.sim import ThresholdDynamics

HERE = Path(__file__).resolve().parent
UM = 1e-3
H = 4 * UM                         # measurement voxel


def write_csv(path: Path, rows: list[dict]):
    if not rows:
        return
    keys = list(rows[0].keys())
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        for r in rows:
            w.writerow({k: _fmt(r.get(k, "")) for k in keys})


def read_csv(path: Path) -> list[dict]:
    with open(path) as f:
        return [{k: _num(v) for k, v in r.items()} for r in csv.DictReader(f)]


def _fmt(v):
    if isinstance(v, (float, np.floating)):
        return f"{float(v):.6g}"
    return v


def _num(v):
    try:
        return int(v)
    except ValueError:
        try:
            return float(v)
        except ValueError:
            return v


def wrms(x, w):
    return float(np.sqrt((w * x * x).sum() / w.sum())) if len(x) else float("nan")


def slope0(y, x, w):
    """Weighted slope through the origin of y against x."""
    return float((w * x * y).sum() / (w * x * x).sum()) if len(x) else float("nan")


# ---------------------------------------------------------------------- spheres
def cmd_spheres(args):
    rows = []
    for n, R0 in ((64, 20.0), (128, 40.0)):
        g = np.arange(n) + 0.5
        c = np.array([n / 2 + 0.3, n / 2 - 0.2, n / 2 + 0.1])
        r = np.sqrt(sum((x - ci) ** 2 for x, ci in zip(np.meshgrid(g, g, g, indexing="ij"), c)))
        lab = np.where(r < R0, 1, 2)
        for name, m, lo, hi, s in (("one kernel", 1.0, 1.0, 1.0, 2.5),
                                   ("two kernels, slowest", 0.36, 0.36, 1.26, 1.5),
                                   ("two kernels, middle", 0.7, 0.36, 1.26, 1.5),
                                   ("two kernels, fastest", 1.26, 0.36, 1.26, 1.5)):
            sim = ThresholdDynamics(lab, np.full((3, 3), m * UM ** 2), np.ones((3, 3)), dx=UM,
                                    s_min=s, m_lo=lo * UM ** 2, m_hi=hi * UM ** 2,
                                    workers=args.workers)
            V0 = sim.vol[1]
            R0e = (3 * V0 / (4 * np.pi)) ** (1 / 3)
            # run until the sphere has lost 40% of R0^2
            steps = int(0.4 * (R0e * UM) ** 2 / (4 * m * UM ** 2) / sim.dt)
            for _ in range(steps):
                sim.step()
            R = (3 * sim.vol[1] / (4 * np.pi)) ** (1 / 3)
            Rex = np.sqrt(R0e ** 2 - 4 * m * sim.t)
            rows.append(dict(case=name, R0_vox=R0e, m_um2_per_min=m, s_alpha_vox=sim.s_a,
                             s_beta_vox=sim.s_b, dt_min=sim.dt, steps=steps, R_end_vox=R,
                             R_exact_vox=Rex, rel_err_radius=(R - Rex) / Rex,
                             rel_err_rate=(R ** 2 - Rex ** 2) / (R0e ** 2 - Rex ** 2),
                             volume_ledger_err_vox=float(np.abs(sim.volumes_direct()
                                                                - sim.vol).max())))
            print(rows[-1])
    write_csv(args.results / "t2_sphere.csv", rows)


# ---------------------------------------------------------------------- herring
def wedge_labels(n, angles, rot=(17, 31, 49)):
    from scipy.spatial.transform import Rotation
    g = np.arange(n) + 0.5 - n / 2
    p = np.stack(np.meshgrid(g, g, g, indexing="ij"), -1) \
        @ Rotation.from_euler("zyx", rot, degrees=True).as_matrix()
    th = np.degrees(np.arctan2(p[..., 1], p[..., 2])) % 360
    b = np.cumsum(angles)
    return np.where(th < b[0], 1, np.where(th < b[1], 2, 3))


def central_angles(sim, half, s_m=1.5):
    rec = M.face_records(sim, s_m)
    tp = M.triple_plaquettes(sim.l1)
    n = sim.shape[0]
    c = np.abs(tp["pos"] - n / 2).max(1) < half
    ja = M.junction_angles(sim, rec, {k: v[c] for k, v in tp.items()}, r_max=12,
                           eps_valid=1e-3)
    full = (ja["triple"] == [1, 2, 3]).all(1)
    return ja["angle"][full]


def cmd_herring(args):
    """Three grains start as 120-degree wedges around a tilted line. With unequal energies the
    junction must turn to Herring's angles; theta_k is the angle inside grain k, opposite the
    face of the other two grains."""
    rows = []
    n = 96
    cases = [("equal", (1, 1, 1), (1, 1, 1)),
             ("g23 = 0.7", (1, 1, 0.7), (1, 1, 1)),
             ("g = 1, 0.8, 0.6", (1, 0.8, 0.6), (1, 1, 1)),
             ("equal energy, m12 = 0.36", (1, 1, 1), (0.36, 1, 1)),
             ("g23 = 0.7, m23 = 0.36", (1, 1, 0.7), (1, 1, 0.36))]
    for name, (g12, g13, g23), (m12, m13, m23) in cases:
        gam = np.ones((4, 4))
        mob = np.ones((4, 4))
        for (a, b), gv, mv in (((1, 2), g12, m12), ((1, 3), g13, m13), ((2, 3), g23, m23)):
            gam[a, b] = gam[b, a] = gv
            mob[a, b] = mob[b, a] = mv
        single = len({m12, m13, m23}) == 1
        sim = ThresholdDynamics(wedge_labels(n, (120, 120, 120)), mob * UM ** 2, gam, dx=UM,
                                s_min=2.5 if single else 1.5, workers=args.workers)
        t_end = 60.0                           # minutes: the junction region has turned
        for _ in range(int(round(t_end / sim.dt))):
            sim.step()
        a = central_angles(sim, 22)
        ex = herring_angles(g23, g13, g12)     # opposite (2,3), (1,3), (1,2): grains 1, 2, 3
        for k in range(3):
            rows.append(dict(case=name, gamma12=g12, gamma13=g13, gamma23=g23, m12=m12,
                             m13=m13, m23=m23, s_alpha_vox=sim.s_a, steps=sim.n_steps,
                             grain=k + 1, angle_expected=ex[k], angle_mean=a[:, k].mean(),
                             angle_std=a[:, k].std(), pieces=len(a),
                             error_deg=a[:, k].mean() - ex[k]))
            print(rows[-1])
    write_csv(args.results / "t2_herring.csv", rows)


# ---------------------------------------------------------------------- per-state analysis
def face_rows(tag, summ, tables, min_valid=0.2):
    f = summ["faces"]
    rows = []
    for k, (i, j) in enumerate(f.pair):
        rows.append(dict(run=tag, state=summ["index"], i=int(i), j=int(j), cls=int(f.cls[k]),
                         m_um2_per_min=tables["m"][i, j] / UM ** 2, gamma=f.gamma[k],
                         area_um2=f.area[k] / UM ** 2, v_um_per_min=f.velocity[k] / UM,
                         kappa_per_um=f.curvature[k] * UM,
                         disp_um=f.displacement[k] / UM,
                         valid_frac=summ["valid_frac"][k]))
    return rows


def law_stats(summ, tables, min_valid=0.2, min_area=4 * H * H):
    """v against m kappa over faces with a usable curvature (area-weighted)."""
    f = summ["faces"]
    m = tables["m"][f.pair[:, 0], f.pair[:, 1]]
    ok = np.isfinite(f.curvature) & (summ["valid_frac"] >= min_valid) & (f.area >= min_area)
    v, mk, w = f.velocity[ok], (m * f.curvature)[ok], f.area[ok]
    return dict(law_faces=int(ok.sum()), law_slope=slope0(v, mk, w),
                law_corr=float(np.corrcoef(v, mk)[0, 1]) if ok.sum() > 2 else np.nan,
                law_rel_rms=wrms(v - mk, w) / wrms(v, w) if ok.sum() else np.nan)


def state_row(tag, run, summ):
    f, g = summ["faces"], summ["grains"]
    dx = run.sim.dx
    r = (3 * g.volume / (4 * np.pi)) ** (1 / 3)
    ev = summ["events"]
    box = float(np.prod([n * dx for n in run.sim.shape]))
    row = dict(run=tag, state=summ["index"], time_min=summ["time"],
               dt_min=summ["dt"] if summ["dt"] is not None else np.nan, steps=summ["steps"],
               interval_steps=summ["interval_steps"], grains=len(g.grain_id),
               faces=len(f.pair), mean_R_um=r.mean() / UM, mean_R2_um2=(r ** 2).mean() / UM ** 2,
               size_cv=r.std() / r.mean(),
               rms_disp_um=wrms(np.nan_to_num(f.displacement), f.area) / UM
               if summ["dt"] is not None else np.nan,
               volume_sum_rel_err=g.volume.sum() / box - 1,
               swept_unassigned_rel=summ["lost"] / max(np.abs(summ["swept"]).sum(), 1e-300),
               curvature_faces_frac=float(np.isfinite(f.curvature).mean()),
               grain_vanish=sum(e["type"] == "grain_vanish" for e in ev),
               face_vanish=sum(e["type"] == "face_vanish" for e in ev),
               face_vanish_switch=sum(e["type"] == "face_vanish"
                                      and e["cause"] == "neighbour_switch" for e in ev),
               face_appear=sum(e["type"] == "face_appear" for e in ev),
               triple_lines=summ["triples"], triangle_violations=summ["triangle_violations"])
    row.update(law_stats(summ, run.tables))
    return row


SIZE_BINS = np.linspace(0, 2.6, 14)
ANGLE_BINS = np.arange(100, 141, 2.0)


def ms_extra(run, rec, tab):
    """Snapshot hook of the isotropic run: MacPherson-Srolovitz terms and junction angles."""
    sim = run.sim
    ms = M.ms_terms(sim)
    rec15 = M.face_records(sim, 1.5)
    ja = M.junction_angles(sim, rec15, M.triple_plaquettes(sim.l1), r_max=12, eps_valid=1e-3)
    return dict(L=ms["L"], L_s1=ms["L_s1"], E=ms["E"], angles=ja["angle"])


def angle_extra(run, rec, tab):
    sim = run.sim
    rec15 = M.face_records(sim, 1.5)
    ja = M.junction_angles(sim, rec15, M.triple_plaquettes(sim.l1), r_max=12, eps_valid=1e-3)
    return dict(angles=ja["angle"], triple=ja["triple"])


def ms_rows(tag, run, summ, min_r_vox=8.0):
    """Per grain: dV/dt (centred) against -2 pi m (L - E / 6)."""
    sim, u, g = run.sim, summ["user"], summ["grains"]
    dx, m = sim.dx, run.cfg.m_iso
    ids = g.grain_id
    L, E = u["L"][ids] * dx, u["E"][ids] * dx
    pred = -2 * np.pi * m * (L - E / 6)
    scale = 2 * np.pi * m * np.maximum(L, E / 6)
    r_vox = (3 * g.volume / (4 * np.pi)) ** (1 / 3) / dx
    rows = []
    for k in range(len(ids)):
        rows.append(dict(run=tag, state=summ["index"], grain=int(ids[k]), R_vox=r_vox[k],
                         volume_um3=g.volume[k] / UM ** 3,
                         dVdt_um3_per_min=g.volume_rate[k] / UM ** 3,
                         L_um=L[k] / UM, E_um=E[k] / UM, pred_um3_per_min=pred[k] / UM ** 3,
                         rel_resid=(g.volume_rate[k] - pred[k]) / scale[k],
                         resolved=int(r_vox[k] >= min_r_vox)))
    return rows


def angle_summary(a):
    return dict(angle_pieces=len(a), angle_mean=float(a.mean()),
                angle_rms_dev=float(np.sqrt(((a - 120) ** 2).mean())),
                angle_median_abs_dev=float(np.median(np.abs(a - 120))))


# ---------------------------------------------------------------------- isotropic run
def cmd_iso(args):
    cfg = RunConfig(name="t2_iso", n=args.n, dx=UM * 256 / args.n, n_grains=args.seeds, seed=11,
                    s_min=2.5, relax_until_grains=args.start_grains, n_states=6,
                    target_disp=H, workers=args.workers, write_labels=False)
    t0 = time.time()
    run = Run(cfg)
    states = run.run(extra_fn=ms_extra, log=print)
    print(f"iso: {run.sim.n_steps} steps, {time.time() - t0:.0f} s wall")
    srows, grows, frows, sizes, angs = [], [], [], [], []
    for s in states:
        row = state_row("iso", run, s)
        mr = ms_rows("iso", run, s)
        res = np.array([r["rel_resid"] for r in mr if r["resolved"]])
        row.update(ms_grains=len(res), ms_mean=float(res.mean()),
                   ms_rms=float(np.sqrt((res ** 2).mean())), ms_max=float(np.abs(res).max()),
                   ms_small_grains=len(mr) - len(res))
        row.update(angle_summary(s["user"]["angles"]))
        srows.append(row)
        grows += mr
        if s["index"] > 0:
            frows += face_rows("iso", s, run.tables)
        r = (3 * s["grains"].volume / (4 * np.pi)) ** (1 / 3)
        hs = np.histogram(r / r.mean(), SIZE_BINS)[0]
        ha = np.histogram(s["user"]["angles"].ravel(), ANGLE_BINS)[0]
        for k in range(len(hs)):
            sizes.append(dict(run="iso", state=s["index"], lo=SIZE_BINS[k], hi=SIZE_BINS[k + 1],
                              count=int(hs[k]), density=hs[k] / hs.sum() / np.diff(SIZE_BINS)[k]))
        for k in range(len(ha)):
            angs.append(dict(run="iso", state=s["index"], lo=ANGLE_BINS[k], hi=ANGLE_BINS[k + 1],
                             count=int(ha[k])))
        print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in row.items()})
    write_csv(args.results / "t2_iso_states.csv", srows)
    write_csv(args.results / "t2_iso_grains.csv", grows)
    write_csv(args.results / "t2_iso_faces.csv", frows)
    write_csv(args.results / "t2_iso_sizes.csv", sizes)
    write_csv(args.results / "t2_iso_angles.csv", angs)
    hist = [dict(run="iso", step=h["step"], time_min=h["time"], grains=h["grains"],
                 mean_R_um=h["mean_r"] / UM, mean_R2_um2=h["mean_r2"] / UM ** 2)
            for h in run.history]
    write_csv(args.results / "t2_iso_history.csv", hist)
    info = dict(n=cfg.n, dx_um=cfg.dx / UM, seeds=cfg.n_grains, relaxed_steps=run.relaxed_steps,
                steps=run.sim.n_steps, s_alpha_vox=run.sim.s_a, dt_min=run.sim.dt,
                slot_overflow=run.sim.overflow)
    (args.results / "t2_iso_run.json").write_text(json.dumps(info, indent=1) + "\n")


# ---------------------------------------------------------------------- anisotropic run
TEXTURE = {"components": 3, "fraction": 0.5, "spread_deg": 5.0}
M_LO, M_HI = 0.36e-6, 1.26e-6


def aniso_config(n, seeds, start, workers, name="t2_aniso", **kw):
    model = json.loads((HERE / "t2_property_model.json").read_text())
    return RunConfig(name=name, n=n, dx=UM * 256 / n, n_grains=seeds, seed=21, model=model,
                     m_lo=M_LO, m_hi=M_HI, texture=TEXTURE, s_min=1.5,
                     relax_until_grains=start, n_states=6, target_disp=H, workers=workers, **kw)


def mobility_rows(tag, run, states, min_valid=0.2, min_area=4 * H * H):
    """Fitted mobility (slope of v against kappa) per class and per bin of assigned m."""
    names = run.model.class_names
    P, V, K, W, Mm, C = [], [], [], [], [], []
    for s in states:
        f = s["faces"]
        ok = np.isfinite(f.curvature) & (s["valid_frac"] >= min_valid) & (f.area >= min_area)
        V.append(f.velocity[ok]); K.append(f.curvature[ok]); W.append(f.area[ok])
        Mm.append(run.tables["m"][f.pair[ok, 0], f.pair[ok, 1]]); C.append(f.cls[ok])
    V, K, W, Mm, C = map(np.concatenate, (V, K, W, Mm, C))
    rows = []

    def add(kind, name, sel):
        if sel.sum() < 3:
            return
        fit = slope0(V[sel], K[sel], W[sel])
        ma = float((W[sel] * K[sel] ** 2 * Mm[sel]).sum() / (W[sel] * K[sel] ** 2).sum())
        rows.append(dict(run=tag, group=kind, name=name, faces=int(sel.sum()),
                         m_assigned_um2_per_min=ma / UM ** 2, m_fit_um2_per_min=fit / UM ** 2,
                         ratio=fit / ma,
                         corr=float(np.corrcoef(V[sel], Mm[sel] * K[sel])[0, 1])))

    for c, nm in enumerate(names):
        add("class", nm, C == c)
    edges = np.quantile(Mm, np.linspace(0, 1, 9))
    for k in range(8):
        add("m bin", f"{edges[k] / UM ** 2:.3f}-{edges[k + 1] / UM ** 2:.3f}",
            (Mm >= edges[k]) & (Mm <= edges[k + 1] if k == 7 else Mm < edges[k + 1]))
    add("all", "all", np.ones(len(V), bool))
    # the null: one mobility for every face
    mbar = float((W * K ** 2 * Mm).sum() / (W * K ** 2).sum())
    rows.append(dict(run=tag, group="null", name="one mobility for all", faces=len(V),
                     m_assigned_um2_per_min=mbar / UM ** 2, m_fit_um2_per_min=np.nan,
                     ratio=wrms(V - mbar * K, W) / wrms(V - Mm * K, W),
                     corr=float(np.corrcoef(V, K)[0, 1])))
    return rows


def d1_rows(tag, kept):
    """Virtual experiment at h = 4 um, D1 (l1local, crofton), evaluator: the states pass
    through the existing chain."""
    from ggm.motion.direct_d1 import d1_direct
    from ggm.motion.evaluate import evaluate
    from ggm.motion.vexp import VirtualExperiment
    rows = []
    meas = []
    for st in kept:
        ve = VirtualExperiment.covering(st.domain["lo"], st.domain["hi"], H, sampling="centre")
        meas.append(ve.run(st))
    for k in range(1, len(kept)):
        outs = d1_direct(meas[k - 1], meas[k], arms=("crofton", "l1local"))
        for arm, out in outs.items():
            res, _ = evaluate([(kept[k], out)], voxel_um=H / UM, n_boot=200)
            d = res["face_displacement"]
            rows.append(dict(run=tag, state=k, arm=arm, faces_truth=res["n_faces_truth"],
                             faces_matched=res["n_faces_matched"],
                             rms_um=d["rms_um"], bias_um=d["bias_um"], rel_rms=d["rel_rms"],
                             rel_bias=d["rel_bias"]))
            print(rows[-1])
    return rows


def cmd_aniso(args):
    cfg = aniso_config(args.n, args.aniso_seeds, args.start_grains, args.workers)
    cfg.n_states = args.aniso_states
    out = args.runs / "aniso"
    t0 = time.time()
    run = Run(cfg)
    cls = run.tables["cls"][np.triu_indices(run.G1, 1)]
    states = run.run(out_dir=out, extra_fn=angle_extra, log=print, keep_states=True)
    print(f"aniso: {run.sim.n_steps} steps, {time.time() - t0:.0f} s wall")
    srows, frows, evrows = [], [], []
    names = run.model.class_names
    for s in states:
        row = state_row("aniso", run, s)
        row.update(angle_summary(s["user"]["angles"]))
        for c, nm in enumerate(names):
            row[f"faces_{nm}"] = int((s["faces"].cls == c).sum())
        srows.append(row)
        if s["index"] > 0:
            frows += face_rows("aniso", s, run.tables)
        for e in s["events"]:
            if e["type"] == "face_vanish":
                evrows.append(dict(run="aniso", state=s["index"], time_min=e["time"],
                                   i=e["pair"][0], j=e["pair"][1], cause=e["cause"],
                                   cls=e["cls"], m_um2_per_min=e["M_gamma"] / UM ** 2,
                                   area_prev_um2=e["area_prev"] / UM ** 2))
        print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in row.items()})
    write_csv(args.results / "t2_aniso_states.csv", srows)
    write_csv(args.results / "t2_aniso_faces.csv", frows)
    write_csv(args.results / "t2_aniso_vanish.csv", evrows)
    write_csv(args.results / "t2_aniso_mobility.csv", mobility_rows("aniso", run, states[1:]))
    # Herring check on the pieces of triple line whose three energies differ most
    hrows = herring_network_rows(run, states)
    write_csv(args.results / "t2_aniso_herring.csv", hrows)
    t1 = time.time()
    write_csv(args.results / "t2_aniso_d1.csv", d1_rows("aniso", run.kept))
    print(f"aniso: chain {time.time() - t1:.0f} s wall")
    info = dict(n=cfg.n, dx_um=cfg.dx / UM, seeds=cfg.n_grains, relaxed_steps=run.relaxed_steps,
                steps=run.sim.n_steps, s_alpha_vox=run.sim.s_a, s_beta_vox=run.sim.s_b,
                dt_min=run.sim.dt, pairs_clipped=run.sim.n_clipped,
                pairs_total=int(len(cls)), slot_overflow=run.sim.overflow,
                pair_class_fractions={nm: float((cls == c).mean())
                                      for c, nm in enumerate(names)},
                states_dir=str(out))
    (args.results / "t2_aniso_run.json").write_text(json.dumps(info, indent=1) + "\n")


def herring_network_rows(run, states):
    """Measured dihedral angles in the anisotropic network against Herring's relation, by
    bins of the expected angle."""
    exp, got = [], []
    g = run.sim.gamma_tab
    for s in states:
        tri, ang = s["user"]["triple"], s["user"]["angles"]
        g01, g02, g12 = g[tri[:, 0], tri[:, 1]], g[tri[:, 0], tri[:, 2]], g[tri[:, 1], tri[:, 2]]
        for k in range(len(tri)):
            exp.append(herring_angles(g12[k], g02[k], g01[k]))
            got.append(ang[k])
    exp, got = np.array(exp).ravel(), np.array(got).ravel()
    rows = []
    edges = [90, 105, 112, 117, 119.5, 120.5, 123, 128, 135, 160]
    for a, b in zip(edges[:-1], edges[1:]):
        sel = (exp >= a) & (exp < b)
        if sel.sum() >= 5:
            rows.append(dict(run="aniso", expected_lo=a, expected_hi=b, angles=int(sel.sum()),
                             expected_mean=exp[sel].mean(), measured_mean=got[sel].mean(),
                             measured_std=got[sel].std(),
                             error_deg=got[sel].mean() - exp[sel].mean()))
    rows.append(dict(run="aniso", expected_lo=90, expected_hi=160, angles=len(exp),
                     expected_mean=exp.mean(), measured_mean=got.mean(),
                     measured_std=float(np.sqrt(((got - exp) ** 2).mean())),
                     error_deg=float((got - exp).mean())))
    return rows


# ---------------------------------------------------------------------- refinement
def cmd_refine(args):
    """One structure (112 seeds in a 128 um box, the density of the main runs) on grids of
    n voxels per side, kernel widths fixed in voxels, so the grid and the time step refine
    together. Relaxation and one interval last the same physical time on every grid."""
    rows, frows = [], []
    plans = [("iso", [64, 96, 128, 192] + ([256] if args.fine else []), 100.0, 300.0),
             ("aniso", [64, 96, 128, 192], 100.0, 300.0)]
    tables = {}
    for tag, levels, t_relax, t_int in plans:
        for n in levels:
            dx = 128 * UM / n
            if tag == "iso":
                cfg = RunConfig(name=f"ref_iso_{n}", n=n, dx=dx, n_grains=112, seed=31, s_min=2.5,
                                n_states=2, workers=args.workers, write_labels=False)
            else:
                cfg = aniso_config(n, 112, None, args.workers, name=f"ref_aniso_{n}",
                                   write_labels=False)
                cfg.dx, cfg.seed, cfg.n_states = dx, 31, 2
            run = Run(cfg)
            dt = run.sim.dt
            cfg.relax_steps = int(round(t_relax / dt))
            cfg.fixed_interval_steps = int(round(t_int / dt))
            assert abs(cfg.relax_steps * dt - t_relax) < 1e-6 * t_relax, (n, dt)
            assert abs(cfg.fixed_interval_steps * dt - t_int) < 1e-6 * t_int, (n, dt)
            t0 = time.time()
            states = run.run(extra_fn=ms_extra if tag == "iso" else angle_extra)
            print(f"refine {tag} n={n}: {run.sim.n_steps} steps, {time.time() - t0:.0f} s wall")
            s = states[1]
            tables[(tag, n)] = (s, run.tables)
            row = dict(run=tag, n=n, dx_um=dx / UM, s_alpha_vox=run.sim.s_a,
                       s_alpha_um=run.sim.s_a * dx / UM, dt_min=dt, steps=run.sim.n_steps,
                       grains=len(s["grains"].grain_id), faces=len(s["faces"].pair),
                       rms_disp_um=wrms(np.nan_to_num(s["faces"].displacement),
                                        s["faces"].area) / UM)
            row.update(law_stats(s, run.tables))
            row.update(angle_summary(s["user"]["angles"]))
            if tag == "iso":
                res = np.array([r["rel_resid"] for r in ms_rows(tag, run, s) if r["resolved"]])
                row.update(ms_grains=len(res), ms_mean=float(res.mean()),
                           ms_rms=float(np.sqrt((res ** 2).mean())))
            else:
                mr = mobility_rows(tag, run, [s])
                for r in mr:
                    if r["group"] == "class":
                        row[f"ratio_{r['name']}"] = r["ratio"]
            rows.append(row)
            print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in row.items()})
            f = s["faces"]
            for k, (i, j) in enumerate(f.pair):
                frows.append(dict(run=tag, n=n, i=int(i), j=int(j),
                                  area_um2=f.area[k] / UM ** 2, disp_um=f.displacement[k] / UM,
                                  v_um_per_min=f.velocity[k] / UM,
                                  kappa_per_um=f.curvature[k] * UM,
                                  valid_frac=s["valid_frac"][k]))
    write_csv(args.results / "t2_refine_levels.csv", rows)
    write_csv(args.results / "t2_refine_faces.csv", frows)
    write_csv(args.results / "t2_refine.csv", refine_compare(frows))


def refine_compare(frows, min_area_um2=64.0):
    """Each grid against the finest of its run, over the faces present on both with an area of
    at least 4 h^2 on the finest: area-weighted RMS difference, relative to the RMS of the
    finest values, and the same in um for the displacement."""
    out = []
    for tag in sorted({r["run"] for r in frows}):
        levels = sorted({r["n"] for r in frows if r["run"] == tag})
        tabs = {n: {(r["i"], r["j"]): r for r in frows if r["run"] == tag and r["n"] == n}
                for n in levels}
        fine = tabs[levels[-1]]
        nbig = sum(r["area_um2"] >= min_area_um2 for r in fine.values())
        for n in levels[:-1]:
            keys = [k for k in tabs[n] if k in fine and fine[k]["area_um2"] >= min_area_um2]
            a = {q: np.array([tabs[n][k][q] for k in keys], float)
                 for q in ("area_um2", "disp_um", "v_um_per_min", "kappa_per_um")}
            b = {q: np.array([fine[k][q] for k in keys], float) for q in a}
            w = b["area_um2"]
            row = dict(run=tag, n=n, n_ref=levels[-1], dx_um=128.0 / n, faces_ref=nbig,
                       faces_matched=len(keys))
            for q, nm in (("disp_um", "disp"), ("v_um_per_min", "velocity"),
                          ("kappa_per_um", "curvature"), ("area_um2", "area")):
                ok = np.isfinite(a[q]) & np.isfinite(b[q])
                row[f"{nm}_rel_rms"] = wrms((a[q] - b[q])[ok], w[ok]) / wrms(b[q][ok], w[ok])
                row[f"{nm}_rel_bias"] = float((w[ok] * (a[q] - b[q])[ok] * np.sign(b[q][ok])).sum()
                                              / (w[ok] * np.abs(b[q][ok])).sum())
            ok = np.isfinite(a["disp_um"]) & np.isfinite(b["disp_um"])
            row["disp_rms_um"] = wrms((a["disp_um"] - b["disp_um"])[ok], w[ok])
            out.append(row)
    return out


# ---------------------------------------------------------------------- gate
def cmd_gate(args):
    R = args.results
    iso = read_csv(R / "t2_iso_states.csv")
    ani = read_csv(R / "t2_aniso_states.csv")
    sph = read_csv(R / "t2_sphere.csv")
    her = read_csv(R / "t2_herring.csv")
    ref = read_csv(R / "t2_refine.csv")
    mob = read_csv(R / "t2_aniso_mobility.csv")
    hist = read_csv(R / "t2_iso_history.csv")
    t = np.array([h["time_min"] for h in hist if h["time_min"] >= 0])
    r2 = np.array([h["mean_R2_um2"] for h in hist if h["time_min"] >= 0])
    A = np.stack([t, np.ones_like(t)], 1)
    coef, res = np.linalg.lstsq(A, r2, rcond=None)[:2]
    r2_fit = 1 - float(res[0]) / float(((r2 - r2.mean()) ** 2).sum())
    cvs = [s["size_cv"] for s in iso]
    prod = {r["run"]: r for r in ref if r["n"] == 128}
    cls = {r["name"]: r for r in mob if r["group"] == "class"}
    null = [r for r in mob if r["group"] == "null"][0]
    g = dict(
        tolerances=dict(ms_rms=0.05, angle_mean_deg=1.0, angle_rms_deg=3.0,
                        disp_rel_rms=0.05, curvature_rel_rms=0.10, growth_r2=0.99,
                        size_cv_change=0.15, class_ratio=0.10, sphere_rate=0.03,
                        herring_deg=2.0),
        grains=dict(iso=[s["grains"] for s in iso], aniso=[s["grains"] for s in ani]),
        ms=dict(rms_worst=max(s["ms_rms"] for s in iso), mean_worst=max(
            abs(s["ms_mean"]) for s in iso), max_worst=max(s["ms_max"] for s in iso)),
        angles=dict(mean_worst_dev=max(abs(s["angle_mean"] - 120) for s in iso),
                    rms_worst=max(s["angle_rms_dev"] for s in iso),
                    herring_worst_deg=max(abs(r["error_deg"]) for r in her)),
        refinement={k: dict(disp_rel_rms=v["disp_rel_rms"], disp_rms_um=v["disp_rms_um"],
                            velocity_rel_rms=v["velocity_rel_rms"],
                            curvature_rel_rms=v["curvature_rel_rms"],
                            area_rel_rms=v["area_rel_rms"], n_ref=v["n_ref"])
                    for k, v in prod.items()},
        volume=dict(sum_rel_err_worst=max(abs(s["volume_sum_rel_err"]) for s in iso + ani),
                    ledger_err_vox=max(r["volume_ledger_err_vox"] for r in sph)),
        growth=dict(r2=r2_fit, slope_um2_per_min=float(coef[0]), size_cv=cvs,
                    size_cv_rel_range=(max(cvs[1:]) - min(cvs[1:])) / np.mean(cvs[1:])),
        mobility=dict(class_ratio={k: v["ratio"] for k, v in cls.items()},
                      null_rms_ratio=null["ratio"]),
        sphere=dict(rate_err_worst=max(abs(r["rel_err_rate"]) for r in sph)),
        v_dt_over_h=dict(iso=[s["rms_disp_um"] / 4 for s in iso[1:]],
                         aniso=[s["rms_disp_um"] / 4 for s in ani[1:]]),
    )
    tol = g["tolerances"]
    g["pass"] = dict(
        grains_100_500=all(100 <= x <= 500 for x in g["grains"]["iso"] + g["grains"]["aniso"]),
        ms=g["ms"]["rms_worst"] <= tol["ms_rms"],
        angles=g["angles"]["mean_worst_dev"] <= tol["angle_mean_deg"]
        and g["angles"]["rms_worst"] <= tol["angle_rms_deg"]
        and g["angles"]["herring_worst_deg"] <= tol["herring_deg"],
        refinement=all(v["disp_rel_rms"] <= tol["disp_rel_rms"]
                       and v["curvature_rel_rms"] <= tol["curvature_rel_rms"]
                       for v in g["refinement"].values()),
        volume=g["volume"]["sum_rel_err_worst"] < 1e-9,
        growth=r2_fit >= tol["growth_r2"]
        and g["growth"]["size_cv_rel_range"] <= tol["size_cv_change"],
        mobility=all(abs(v - 1) <= tol["class_ratio"] for v in
                     g["mobility"]["class_ratio"].values()),
        sphere=g["sphere"]["rate_err_worst"] <= tol["sphere_rate"])
    g["pass"]["all"] = all(g["pass"].values())
    (R / "t2_gate.json").write_text(json.dumps(g, indent=1, default=float) + "\n")
    print(json.dumps(g["pass"], indent=1))


# ---------------------------------------------------------------------- plots
def cmd_plots(args):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    R = args.results
    col = plt.rcParams["axes.prop_cycle"].by_key()["color"]

    # ---- G-sim, isotropic
    iso = read_csv(R / "t2_iso_states.csv")
    gr = read_csv(R / "t2_iso_grains.csv")
    hist = read_csv(R / "t2_iso_history.csv")
    fig, ax = plt.subplots(2, 3, figsize=(15, 9))
    a = ax[0, 0]
    x = np.array([g["pred_um3_per_min"] for g in gr if g["resolved"]])
    y = np.array([g["dVdt_um3_per_min"] for g in gr if g["resolved"]])
    a.plot(x, y, ".", ms=3, alpha=0.5)
    lim = [min(x.min(), y.min()), max(x.max(), y.max())]
    a.plot(lim, lim, "k-", lw=0.8)
    a.set_xlabel("-2 pi m (L - E/6)  (um^3/min)")
    a.set_ylabel("dV/dt  (um^3/min)")
    a.set_title(f"MacPherson-Srolovitz, {len(x)} grain states")
    a = ax[0, 1]
    res = np.array([g["rel_resid"] for g in gr if g["resolved"]])
    a.hist(100 * res, bins=40)
    a.set_xlabel("MS residual, % of 2 pi m max(L, E/6)")
    a.set_ylabel("grain states")
    a.set_title(f"mean {100 * res.mean():+.2f}%, RMS {100 * np.sqrt((res ** 2).mean()):.2f}%")
    a = ax[0, 2]
    an = read_csv(R / "t2_iso_angles.csv")
    for s in sorted({r["state"] for r in an}):
        rr = [r for r in an if r["state"] == s]
        c = np.array([r["count"] for r in rr], float)
        a.step([r["lo"] for r in rr], c / c.sum(), where="post", label=f"state {s}")
    a.axvline(120, color="k", lw=0.8)
    a.set_xlabel("dihedral angle (degrees)")
    a.set_ylabel("fraction of angles")
    a.set_title("junction angles, equal energies")
    a.legend(fontsize=8)
    a = ax[1, 0]
    t = np.array([h["time_min"] for h in hist])
    r2 = np.array([h["mean_R2_um2"] for h in hist])
    a.plot(t, r2, "-", label="<R^2>")
    k = t >= 0
    cf = np.polyfit(t[k], r2[k], 1)
    a.plot(t[k], np.polyval(cf, t[k]), "k--", lw=0.8, label=f"fit, {cf[0]:.3f} um^2/min")
    for s in iso:
        a.axvline(s["time_min"], color="0.8", lw=0.6)
    a2 = a.twinx()
    a2.plot(t, [h["grains"] for h in hist], color=col[1])
    a2.set_ylabel("grains", color=col[1])
    a.set_xlabel("time (min); state 0 at t = 0, grey lines = states")
    a.set_ylabel("<R^2> (um^2)")
    a.set_title("parabolic growth")
    a.legend(fontsize=8)
    a = ax[1, 1]
    sz = read_csv(R / "t2_iso_sizes.csv")
    for s in sorted({r["state"] for r in sz}):
        rr = [r for r in sz if r["state"] == s]
        a.plot([(r["lo"] + r["hi"]) / 2 for r in rr], [r["density"] for r in rr], "-o", ms=3,
               label=f"state {s}, {iso[s]['grains']} grains")
    a.set_xlabel("R / <R>")
    a.set_ylabel("density")
    a.set_title("size distribution")
    a.legend(fontsize=8)
    a = ax[1, 2]
    fr = [f for f in read_csv(R / "t2_iso_faces.csv")
          if f["valid_frac"] >= 0.2 and f["area_um2"] >= 64 and np.isfinite(f["kappa_per_um"])]
    x = np.array([f["m_um2_per_min"] * f["kappa_per_um"] for f in fr], float)
    y = np.array([f["v_um_per_min"] for f in fr], float)
    a.plot(x, y, ".", ms=2, alpha=0.4)
    lim = [np.nanmin(x), np.nanmax(x)]
    a.plot(lim, lim, "k-", lw=0.8)
    a.set_xlabel("m kappa (um/min), curvature groundtruth")
    a.set_ylabel("face velocity groundtruth (um/min)")
    a.set_title(f"v = m kappa, {len(x)} faces, slope "
                f"{np.mean([s['law_slope'] for s in iso]):.3f}")
    fig.suptitle("T2 G-sim, isotropic run (256^3 fine voxels of 1 um, one kernel of 2.5 voxels)")
    fig.tight_layout()
    fig.savefig(R / "t2_gsim.png", dpi=110)
    plt.close(fig)

    # ---- refinement
    ref = read_csv(R / "t2_refine.csv")
    lev = read_csv(R / "t2_refine_levels.csv")
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.6))
    for k, tag in enumerate(("iso", "aniso")):
        rr = [r for r in ref if r["run"] == tag]
        dx = [r["dx_um"] for r in rr]
        for q, nm in (("disp_rel_rms", "displacement"), ("velocity_rel_rms", "velocity"),
                      ("curvature_rel_rms", "curvature"), ("area_rel_rms", "area")):
            ax[k].loglog(dx, [r[q] for r in rr], "-o", label=nm)
        ax[k].axvline(1.0, color="0.7", lw=0.8)
        ax[k].set_xlabel("fine voxel dx (um); main runs use 1 um")
        ax[k].set_ylabel(f"relative RMS difference from n = {rr[0]['n_ref']}")
        ax[k].set_title(f"{tag}: face groundtruth under refinement")
        ax[k].legend(fontsize=8)
        ax[k].grid(alpha=0.3, which="both")
    a = ax[2]
    for tag in ("iso", "aniso"):
        rr = [r for r in lev if r["run"] == tag]
        a.plot([r["dx_um"] for r in rr], [r["law_slope"] for r in rr], "-o",
               label=f"{tag}: slope of v against m kappa")
        a.plot([r["dx_um"] for r in rr], [r["angle_rms_dev"] / 10 + 1 for r in rr], "--s",
               label=f"{tag}: 1 + angle RMS deviation / 10 deg" if tag == "iso"
               else f"{tag}: same, against 120 deg (energies differ)")
    a.axhline(1, color="k", lw=0.8)
    a.set_xlabel("fine voxel dx (um)")
    a.set_title("law and junction angles against resolution")
    a.legend(fontsize=7)
    a.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(R / "t2_refine.png", dpi=110)
    plt.close(fig)

    # ---- anisotropic
    mob = read_csv(R / "t2_aniso_mobility.csv")
    fr = [f for f in read_csv(R / "t2_aniso_faces.csv")
          if f["valid_frac"] >= 0.2 and f["area_um2"] >= 64 and np.isfinite(f["kappa_per_um"])]
    model = json.loads((HERE / "t2_property_model.json").read_text())
    names = [c["name"] for c in model["classes"]] + [model["background"]["name"]]
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.6))
    a = ax[0]
    for c, nm in reversed(list(enumerate(names))):
        sel = [f for f in fr if f["cls"] == c]
        a.plot([f["kappa_per_um"] for f in sel], [f["v_um_per_min"] for f in sel], ".", ms=3,
               alpha=0.5, color=col[c], label=f"{nm} ({len(sel)})")
        r = [m for m in mob if m["group"] == "class" and m["name"] == nm]
        if r:
            xs = np.array([-0.12, 0.12])
            a.plot(xs, r[0]["m_assigned_um2_per_min"] * xs, "-", color=col[c], lw=0.8)
    a.set_xlabel("face curvature groundtruth (1/um)")
    a.set_ylabel("face velocity groundtruth (um/min)")
    a.set_title("faces by class; lines = assigned mean mobility")
    a.legend(fontsize=8)
    a = ax[1]
    rr = [m for m in mob if m["group"] == "m bin"]
    a.plot([m["m_assigned_um2_per_min"] for m in rr], [m["m_fit_um2_per_min"] for m in rr],
           "o", label="octiles of assigned m")
    for c, nm in enumerate(names):
        r = [m for m in mob if m["group"] == "class" and m["name"] == nm]
        if r:
            a.plot(r[0]["m_assigned_um2_per_min"], r[0]["m_fit_um2_per_min"], "s", ms=10,
                   mfc="none", color=col[c], label=f"class {nm}")
    a.plot([0.2, 1.4], [0.2, 1.4], "k-", lw=0.8)
    a.set_xlabel("assigned m = M gamma (um^2/min)")
    a.set_ylabel("slope of v against kappa (um^2/min)")
    a.set_title("mobility read back from the groundtruth")
    a.legend(fontsize=8)
    a = ax[2]
    st = read_csv(R / "t2_aniso_states.csv")
    x = [s["state"] for s in st]
    a.plot(x, [s["grains"] for s in st], "-o", label="grains")
    a.plot(x, [s["faces"] / 10 for s in st], "-o", label="faces / 10")
    a.plot(x[1:], [s["face_vanish"] / 10 for s in st[1:]], "-s", label="faces vanished / 10")
    a.plot(x[1:], [s["grain_vanish"] for s in st[1:]], "-s", label="grains vanished")
    a.set_xlabel("state")
    a.set_title("anisotropic run: counts and events per interval")
    a.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(R / "t2_aniso.png", dpi=110)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["spheres", "herring", "iso", "aniso", "refine", "plots",
                                    "gate", "all"])
    ap.add_argument("--results", type=Path, default=Path("docs/boundary_motion/results"))
    ap.add_argument("--runs", type=Path, default=Path("runs/t2"))
    ap.add_argument("--n", type=int, default=256, help="fine voxels per side (box 256 um)")
    ap.add_argument("--seeds", type=int, default=900)
    ap.add_argument("--start-grains", type=int, default=500)
    ap.add_argument("--aniso-seeds", type=int, default=800)
    ap.add_argument("--aniso-states", type=int, default=5)
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--fine", action="store_true", help="refine: add the 256 grid (iso)")
    args = ap.parse_args()
    args.results.mkdir(parents=True, exist_ok=True)
    cmds = dict(spheres=cmd_spheres, herring=cmd_herring, iso=cmd_iso, aniso=cmd_aniso,
                refine=cmd_refine, plots=cmd_plots, gate=cmd_gate)
    for c in (list(cmds) if args.cmd == "all" else [args.cmd]):
        cmds[c](args)


if __name__ == "__main__":
    main()
