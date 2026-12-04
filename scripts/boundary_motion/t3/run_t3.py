"""T3a: Anneal0-seeded simulator. T2's threshold dynamics from the measured Anneal0 grains in a
fixed exterior (neutral wetting), its checks and its groundtruth runs.

    uv run --group dev python scripts/boundary_motion/t3/run_t3.py <command>

Commands (slim results to --results, large outputs to --runs = runs/t3a):

    start     start state, (t1) report, fine labels of the chosen grid, pair tables of A and B
    probe     cost probe: a few timed steps and one snapshot on a grid (--factor, --box)
    equal     equal-energy check on a sub-box at the chosen grid: junction and contact angles
    refine    common start on a sub-box at the grid and the half grid, two fixed intervals:
              groundtruth error of displacement, velocity, curvature (t3)
    run       a main run: --tag A (measured orientations), B (permuted, seed 51), C (equal M and
              gamma), A2 (E0b: measured orientations, pair seed 71, otherwise A; --start points
              at runs/t3a/start, its pair table is written under --runs); states, groundtruth,
              virtual experiment at h = 4 um
    gate      t3a_gate.json from the results

No wall-clock times are written to the per-state results; the run summaries record wall time and
peak memory of each command (G-cost, t4).
"""
from __future__ import annotations

import argparse
import json
import resource
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "boundary_motion" / "t2"))

import run_t2 as T2                                                   # noqa: E402
from ggm.motion.properties import PropertyModel                       # noqa: E402
from ggm.motion.t2 import measure as M                                # noqa: E402
from ggm.motion.t2.run import RunConfig                               # noqa: E402
from ggm.motion.t2.setup import pair_tables                           # noqa: E402
from ggm.motion.t3 import start as S                                  # noqa: E402
from ggm.motion.t3 import walls as W                                  # noqa: E402
from ggm.motion.t3.run import T3Run, measured_volume                  # noqa: E402

UM = 1e-3
H = 4 * UM
MODEL_PATH = ROOT / "scripts" / "boundary_motion" / "t2" / "t2_property_model.json"
M_LO, M_HI = T2.M_LO, T2.M_HI          # kernel span of the T2 model (D-N65)
FACTOR = 2                             # chosen grid: h / 2 = 2 um, full volume (N141)
SIGMA = 1.0                            # upsampling smoothing, fine voxels (2 um), N142
MARGIN = 10                            # exterior voxels around the mask (>= kernel pad 9)
PERM_SEED = 51                         # B: orientations permuted among grains
PAIR_SEED = 52                         # pair draws (M gamma, gamma scatter), A and B
PAIR_SEED_A2 = 71                      # A2 (E0b, N164): measured orientations, other pair draw
SETTLE_STEPS = 4                       # steps before state 0 (50 min at 2 um), N143
CORE_UM = 20.0                         # core: at least 5 h from the exterior (t5)
# refinement and equal-energy sub-box (measured voxels): full height, 240 um square at the axis
SUBBOX = [[0, 70], [147, 207], [170, 230]]
REFINE_T = dict(settle=50.0, interval=250.0, window=25.0)          # minutes
# tolerances, fixed before any T3a run (t2)
TOL = dict(angle_mean_deg=1.0, angle_rms_deg=3.0, herring_bin_deg=2.0, class_slope=0.10,
           volume_rel=1e-3, contact_mean_deg=1.0, contact_median_abs_deg=3.0,
           wall_hours=3.0, peak_gb=8.0, grains_min=100)


def peak_gb() -> float:
    r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return r / 1e9 if sys.platform == "darwin" else r / 1e6


def model_dict() -> dict:
    return json.loads(MODEL_PATH.read_text())


def write_json(path: Path, obj):
    path.write_text(json.dumps(obj, indent=1, default=float) + "\n")


# ---------------------------------------------------------------------- start
def cmd_start(args):
    t0 = time.time()
    model = PropertyModel.from_dict(model_dict())
    st = S.build_start(ROOT / "data" / "anneal0_4um.npz")
    qa, qb = st.quats, S.permuted_quats(st.quats, PERM_SEED)
    rep = dict(start=st.report)
    fg = S.upsample(st, FACTOR, MARGIN, sigma=SIGMA)
    rep["fine"] = fg.report
    for tag, q in (("A", qa), ("B", qb)):
        r = {}
        fc = S.face_classes(st.labels, q, model)
        r["measured_grid"] = dict(faces=int(len(fc["pair"])),
                                  classes=S.class_fractions(fc, model.class_names))
        fcf = S.face_classes(fg.labels, q, model)
        r["fine_grid"] = dict(faces=int(len(fcf["pair"])),
                              classes=S.class_fractions(fcf, model.class_names))
        r["all_pairs_sampled"] = S.all_pair_fractions(q, model, 200000)
        rep[tag] = r
    rep["t2_reference"] = "T2 twin pairs 2.5% (seed 21), 1.3% (seed 41), over all pairs"
    out = args.runs / "start"
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / "start.npz", labels=st.labels.astype(np.int16), quats_A=qa,
                        quats_B=qb, orig_id=st.orig_id, spacing=st.spacing, origin=st.origin,
                        mask=st.mask)
    np.savez_compressed(out / f"fine_f{FACTOR}.npz", labels=fg.labels, spacing=fg.spacing,
                        origin=fg.origin, factor=fg.factor)
    sm = st.sample
    np.savez(out / "sample_mask.npz", point=sm.point, axis=sm.axis, theta=sm.theta,
             radius=sm.radius, cyl_radius=sm.cyl_radius, cyl_rms=sm.cyl_rms,
             excluded=np.array(sm.excluded))
    for tag, q in (("A", qa), ("B", qb)):
        t1 = time.time()
        tb = pair_tables(q, model, PAIR_SEED)
        np.savez_compressed(out / f"tables_{tag}.npz", **tb)
        print(f"tables {tag}: {time.time() - t1:.0f} s", flush=True)
    rep["wall_s"] = time.time() - t0
    rep["peak_gb"] = peak_gb()
    write_json(args.results / "t3a_start.json", rep)
    for tag in ("A", "B"):
        print(tag, json.dumps(rep[tag]["measured_grid"]), rep[tag]["all_pairs_sampled"])
    print(json.dumps(rep["fine"]))


def load_sample_mask(runs: Path) -> S.SampleMask:
    z = np.load(runs / "start" / "sample_mask.npz")
    sm = S.SampleMask(z["point"], z["axis"], z["theta"], z["radius"], float(z["cyl_radius"]),
                      float(z["cyl_rms"]))
    sm.excluded = z["excluded"].tolist()
    return sm


def load_start(runs: Path) -> S.StartState:
    z = np.load(runs / "start" / "start.npz")
    st = S.StartState(labels=z["labels"].astype(np.int32), quats=z["quats_A"],
                      orig_id=z["orig_id"], mask=z["mask"], spacing=z["spacing"],
                      origin=z["origin"], sample=load_sample_mask(runs), report={})
    st.quats_B = z["quats_B"]
    return st


def tables_for(tag: str, runs: Path, G1: int, quats=None, out: Path | None = None) -> dict:
    if tag == "C":
        return dict(m=np.full((G1, G1), 1.0e-6), gamma=np.ones((G1, G1)),
                    cls=np.full((G1, G1), -1, np.int64))
    if tag == "A2":
        p = out / "tables_A2.npz"
        if not p.exists():
            tb = pair_tables(quats, PropertyModel.from_dict(model_dict()), PAIR_SEED_A2)
            out.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(p, **tb)
            return tb
        z = np.load(p)
        return {k: z[k] for k in z.files}
    z = np.load(runs / "start" / f"tables_{tag}.npz")
    return {k: z[k] for k in z.files}


def t3_config(name, dx, tag, workers, **kw) -> RunConfig:
    """Same kernels for A, B and C (two Gaussians spanning M_LO to M_HI, s_min 1.5), so the
    runs differ only in the pair properties."""
    return RunConfig(name=name, dx=dx, model=None if tag == "C" else model_dict(),
                     m_iso=1.0e-6, m_lo=M_LO, m_hi=M_HI, s_min=1.5, workers=workers,
                     exterior=True, target_disp=H, **kw)


# ---------------------------------------------------------------------- snapshot hook
class Hook:
    """Per snapshot: junction angles (s_m 1.5, as T2), contact angles at the wall, wall and
    volume state, grains in the core."""

    def __init__(self, labels, sample, origin, dx, z_walls, core_um=CORE_UM):
        self.mask_count = int((labels > 0).sum())
        self.core = W.core_mask(labels, core_um * UM / dx)
        self.ww = W.exterior_blur(labels, 1.5)
        self.sample, self.origin, self.dx, self.z_walls = sample, origin, dx, z_walls

    def __call__(self, run, rec, tab):
        sim = run.sim
        rec15 = M.face_records(sim, 1.5)
        tp = M.triple_plaquettes(sim.l1)
        ja = M.junction_angles(sim, rec15, tp, r_max=12, eps_valid=1e-3)
        ca = W.contact_angles(sim, rec15, tp, self.ww, self.sample, self.origin, self.dx,
                              self.z_walls)
        ws = W.wall_state(sim, self.mask_count, self.core)
        return dict(angles=ja["angle"], triple=ja["triple"], contact=ca, wall=ws)


def z_walls_of(labels, origin, dx):
    occ = np.flatnonzero((labels > 0).any(axis=(1, 2)))
    return (origin[0] + (occ[0] - 0.5) * dx, origin[0] + (occ[-1] + 0.5) * dx)


def contact_summary(ca) -> dict:
    d = ca["dev_deg"]
    if len(d) == 0:
        return dict(contact_pieces=0)
    out = dict(contact_pieces=int(len(d)), contact_mean_deg=float(d.mean()),
               contact_median_abs_deg=float(np.median(np.abs(d))),
               contact_rms_deg=float(np.sqrt((d ** 2).mean())))
    for w, nm in ((0, "lateral"), (1, "end")):
        s = d[ca["wall"] == w]
        out[f"contact_{nm}_pieces"] = int(len(s))
        if len(s):
            out[f"contact_{nm}_mean_deg"] = float(s.mean())
            out[f"contact_{nm}_median_abs_deg"] = float(np.median(np.abs(s)))
    return out


def angle_hist_rows(tag, states, key="angles"):
    rows = []
    for s in states:
        a = s["user"][key]
        h = np.histogram(a.ravel(), T2.ANGLE_BINS)[0]
        for k in range(len(h)):
            rows.append(dict(run=tag, state=s["index"], lo=T2.ANGLE_BINS[k],
                             hi=T2.ANGLE_BINS[k + 1], count=int(h[k])))
    return rows


# ---------------------------------------------------------------------- equal-energy sub-box
def cmd_equal(args):
    """Equal M and gamma with the main runs' kernels on SUBBOX at the chosen grid (walls on
    every side, the cut faces included): junction angles near 120 degrees, contact angles near
    90, volume and wall."""
    t0 = time.time()
    st = load_start(args.runs)
    fg = S.upsample(st, FACTOR, MARGIN, sigma=SIGMA, box=SUBBOX)
    lab = fg.labels
    G1 = int(st.quats.shape[0])
    # cut faces of the box are walls too: normals from the box, not the cylinder
    sm = BoxWallMask(st.sample, fg)
    hook = Hook(lab, sm, fg.origin, fg.spacing, z_walls_of(lab, fg.origin, fg.spacing))
    cfg = t3_config("t3a_equal", fg.spacing, "C", args.workers, relax_steps=SETTLE_STEPS,
                    n_states=3, write_labels=False, fixed_interval_steps=10)
    run = T3Run(cfg, lab, tables_for("C", args.runs, G1), st.quats, fg.origin)
    states = run.run(extra_fn=hook, log=print)
    rows = []
    for s in states:
        a = s["user"]["angles"]
        row = dict(run="equal", state=s["index"], time_min=s["time"],
                   grains=len(s["grains"].grain_id), **T2.angle_summary(a))
        row.update(contact_summary(s["user"]["contact"]))
        row.update(s["user"]["wall"])
        rows.append(row)
        print(row, flush=True)
    T2.write_csv(args.results / "t3a_equal.csv", rows)
    T2.write_csv(args.results / "t3a_equal_angles.csv", angle_hist_rows("equal", states))
    write_json(args.results / "t3a_equal_run.json",
               dict(box_measured_vox=SUBBOX, fine=fg.report, steps=run.sim.n_steps,
                    dt_min=run.sim.dt, s_alpha=run.sim.s_a, s_beta=run.sim.s_b,
                    wall_s=time.time() - t0, peak_gb=peak_gb()))


class BoxWallMask:
    """Wall normals for a sub-box: the cylinder wall where it bounds the region, the box faces
    elsewhere (nearest of the two)."""

    def __init__(self, sample: S.SampleMask, fg: S.FineGrid):
        self.s = sample
        occ = np.argwhere(fg.labels > 0)
        self.lo = fg.origin + (occ.min(0) - 0.5) * fg.spacing
        self.hi = fg.origin + (occ.max(0) + 0.5) * fg.spacing

    def polar(self, z, y, x):
        return self.s.polar(z, y, x)

    def edge(self, th):
        return self.s.edge(th)

    def lateral_distance(self, z, y, x):
        d = self.s.lateral_distance(z, y, x)
        for ax, c in ((1, y), (2, x)):
            d = np.minimum(d, np.minimum(np.abs(c - self.lo[ax]), np.abs(c - self.hi[ax])))
        return d

    def wall_normal(self, z, y, x):
        nw = self.s.wall_normal(z, y, x)
        d_cyl = self.s.lateral_distance(z, y, x)
        p = np.stack([z, y, x], -1)
        for ax in (1, 2):
            for side, sg in ((self.lo, -1.0), (self.hi, 1.0)):
                d = np.abs(p[:, ax] - side[ax])
                sel = d < d_cyl
                nw[sel] = 0
                nw[sel, ax] = sg
                d_cyl = np.where(sel, d, d_cyl)
        return nw


# ---------------------------------------------------------------------- refinement
def cmd_refine(args):
    """Common start: the same measured labels on SUBBOX upsampled to the grid (h / FACTOR) and
    the half grid (h / 2 FACTOR) with the same physical smoothing (2 um), settle, then two
    fixed intervals; faces compared with the half grid (T2's refine_common_compare: faces of
    at least 64 um^2, velocity on faces present through the rate window on both grids)."""
    from dataclasses import replace
    t0 = time.time()
    st = load_start(args.runs)
    G1 = int(st.quats.shape[0])
    tb = tables_for(args.refine_tag, args.runs, G1)
    rows, frows, info = [], [], {}
    for f in (FACTOR, 2 * FACTOR):
        t1 = time.time()
        fg = S.upsample(st, f, MARGIN * f // FACTOR, sigma=SIGMA * f / FACTOR, box=SUBBOX)
        dx = fg.spacing
        cfg = t3_config(f"t3a_refine_{f}", dx, args.refine_tag, args.workers,
                        write_labels=False)
        dt = (cfg.s_min * dx) ** 2 / (2 * cfg.m_lo)
        hw = max(1, int(round(REFINE_T["window"] / (2 * dt))))
        cfg = replace(cfg, n_states=3, half_window=hw,
                      relax_steps=int(round(REFINE_T["settle"] / dt)),
                      fixed_interval_steps=int(round(REFINE_T["interval"] / dt)))
        run = PersistT3Run(cfg, fg.labels, tb, st.quats if args.refine_tag != "B"
                           else st.quats_B, fg.origin)
        assert abs(run.sim.dt - dt) < 1e-9 * dt
        states = run.run()
        info[f] = dict(fine=fg.report, steps=run.sim.n_steps, dt_min=dt, window_min=2 * hw * dt,
                       wall_s=time.time() - t1)
        print(f"refine f={f}: {run.sim.n_steps} steps, {time.time() - t1:.0f} s", flush=True)
        for s in states:
            fc = s["faces"]
            rows.append(dict(run=args.refine_tag, n=f, dx_um=dx / UM, state=s["index"],
                             dt_min=dt, window_min=2 * hw * dt,
                             grains=len(s["grains"].grain_id), faces=len(fc.pair),
                             rms_disp_um=T2.wrms(np.nan_to_num(fc.displacement), fc.area) / UM
                             if s["dt"] is not None else np.nan))
            for q, (i, j) in enumerate(fc.pair):
                frows.append(dict(run=args.refine_tag, n=f, state=s["index"], i=int(i),
                                  j=int(j), area_um2=fc.area[q] / UM ** 2,
                                  disp_um=fc.displacement[q] / UM,
                                  v_um_per_min=fc.velocity[q] / UM,
                                  kappa_per_um=fc.curvature[q] * UM,
                                  valid_frac=s["valid_frac"][q], persist=int(s["persist"][q])))
    cmp_rows = T2.refine_common_compare(frows)
    for r in cmp_rows:
        r["dx_um"] = H / UM / r["n"]
    sfx = args.refine_tag
    T2.write_csv(args.results / f"t3a_refine_levels_{sfx}.csv", rows)
    T2.write_csv(args.results / f"t3a_refine_{sfx}.csv", cmp_rows)
    (args.runs / "refine").mkdir(parents=True, exist_ok=True)
    T2.write_csv(args.runs / "refine" / f"t3a_refine_faces_{sfx}.csv", frows)
    write_json(args.results / f"t3a_refine_run_{sfx}.json",
               dict(box_measured_vox=SUBBOX, schedule_min=REFINE_T, levels=info,
                    wall_s=time.time() - t0, peak_gb=peak_gb()))
    for r in cmp_rows:
        print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()})


class PersistT3Run(T3Run):
    """T3Run that records whether each face existed through the rate window (as T2's
    PersistRun)."""

    def __init__(self, *a, **kw):
        from collections import deque
        self._seen = deque(maxlen=2 * a[0].half_window + 1)
        super().__init__(*a, **kw)

    def step(self):
        super().step()
        self._seen.append(self.nadj > 0)

    def _finish(self, p, out_dir=None):
        summ, st = super()._finish(p, out_dir)
        nst = max(len(self._seen) - 1, 1)
        alive = np.logical_and.reduce(list(self._seen)[-nst:])
        pair = summ["faces"].pair
        summ["persist"] = alive[pair[:, 0], pair[:, 1]]
        return summ, st


# ---------------------------------------------------------------------- main runs
def cmd_run(args):
    t0 = time.time()
    tag = args.tag
    srun = args.start or args.runs                     # directory holding start/
    st = load_start(srun)
    z = np.load(srun / "start" / f"fine_f{FACTOR}.npz")
    lab, dx, origin = z["labels"], float(z["spacing"]), z["origin"]
    quats = st.quats_B if tag == "B" else st.quats
    G1 = int(quats.shape[0])
    tb = tables_for(tag, srun, G1, quats, args.runs)
    hook = Hook(lab, st.sample, origin, dx, z_walls_of(lab, origin, dx))
    cfg = t3_config(f"t3a_{tag}", dx, tag, args.workers, relax_steps=SETTLE_STEPS,
                    n_states=args.states, write_labels=True, max_interval_steps=400)
    info = dict(realization=tag, start="data/anneal0_4um.npz via ggm.motion.t3.start",
                factor=FACTOR, sigma_vox=SIGMA, margin_vox=MARGIN, perm_seed=PERM_SEED
                if tag == "B" else None,
                pair_seed=None if tag == "C" else (PAIR_SEED_A2 if tag == "A2" else PAIR_SEED),
                grain_ids="start-state ids 1..G; orig_id maps them to the measured file",
                orig_id=st.orig_id.tolist(),
                equal_properties=tag == "C")
    run = T3Run(cfg, lab, tb, quats, origin, info)
    del lab
    out = args.runs / tag
    states = run.run(out_dir=out / "states", extra_fn=hook, log=lambda m: print(m, flush=True),
                     keep_states=True)
    t_sim = time.time() - t0
    print(f"run {tag}: {run.sim.n_steps} steps, {t_sim:.0f} s", flush=True)
    srows, frows, evrows, crows = [], [], [], []
    for s in states:
        row = T2.state_row(tag, run, s)
        row.pop("volume_sum_rel_err")           # box includes the exterior; see wall columns
        row.update(T2.angle_summary(s["user"]["angles"]))
        row.update(contact_summary(s["user"]["contact"]))
        row.update(s["user"]["wall"])
        if run.model is not None:
            for c, nm in enumerate(run.model.class_names):
                row[f"faces_{nm}"] = int((s["faces"].cls == c).sum())
        srows.append(row)
        if s["index"] > 0:
            frows += T2.face_rows(tag, s, run.tables)
        for e in s["events"]:
            if e["type"] == "face_vanish":
                evrows.append(dict(run=tag, state=s["index"], time_min=e["time"],
                                   i=e["pair"][0], j=e["pair"][1], cause=e["cause"],
                                   cls=e["cls"], m_um2_per_min=e["M_gamma"] / UM ** 2,
                                   area_prev_um2=e["area_prev"] / UM ** 2))
        ca = s["user"]["contact"]
        for k in range(len(ca["dev_deg"])):
            crows.append(dict(run=tag, state=s["index"], i=int(ca["pair"][k, 0]),
                              j=int(ca["pair"][k, 1]), wall=int(ca["wall"][k]),
                              dev_deg=float(ca["dev_deg"][k]), npts=int(ca["npts"][k])))
        print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in row.items()},
              flush=True)
    r = args.results
    T2.write_csv(r / f"t3a_{tag}_states.csv", srows)
    T2.write_csv(r / f"t3a_{tag}_angles.csv", angle_hist_rows(tag, states))
    (out / "tables").mkdir(parents=True, exist_ok=True)
    T2.write_csv(out / "tables" / f"t3a_{tag}_faces.csv", frows)
    T2.write_csv(out / "tables" / f"t3a_{tag}_contact.csv", crows)
    T2.write_csv(r / f"t3a_{tag}_vanish.csv", evrows)
    T2.write_csv(r / f"t3a_{tag}_contact_hist.csv", contact_hist(tag, crows))
    if run.model is not None:
        T2.write_csv(r / f"t3a_{tag}_mobility.csv", T2.mobility_rows(tag, run, states[1:]))
        T2.write_csv(r / f"t3a_{tag}_herring.csv", T2.herring_network_rows(run, states))
    peak_run = peak_gb()
    # virtual experiment at h = 4 um, centre-point sampling, on the measured grid
    t1 = time.time()
    (out / "vexp").mkdir(parents=True, exist_ok=True)
    vrows = []
    for gst in run.kept:
        mv = measured_volume(gst, H)
        mv.save(out / "vexp" / f"{gst.state_id}_h4.npz")
        vrows.append(dict(run=tag, state_id=gst.state_id, shape=list(mv.labels.shape),
                          labels=int(len(np.unique(mv.labels[mv.labels > 0])))))
    print(f"vexp {tag}: {time.time() - t1:.0f} s", flush=True)
    cls = run.tables["cls"][np.triu_indices(G1, 1)][G1 - 1:] if tag != "C" else None
    write_json(r / f"t3a_{tag}_run.json",
               dict(realization=tag, factor=FACTOR, dx_um=dx / UM, shape=list(run.sim.shape),
                    mask_voxels=hook.mask_count, grains_state0=len(states[0]["grains"].grain_id),
                    relaxed_steps=run.relaxed_steps, steps=run.sim.n_steps,
                    s_alpha_vox=run.sim.s_a, s_beta_vox=run.sim.s_b, dt_min=run.sim.dt,
                    pairs_clipped=run.sim.n_clipped, slot_overflow=run.sim.overflow,
                    kernel_mass_margin=run.sim.mass_margin, workers=args.workers,
                    wall_s_sim=t_sim, wall_s_total=time.time() - t0, peak_gb_sim=peak_run,
                    peak_gb_total=peak_gb(), vexp=vrows, states_dir=str(out / "states"),
                    pair_class_fractions=None if cls is None else
                    {nm: float((cls == c).mean()) for c, nm in
                     enumerate(run.model.class_names)}))


def contact_hist(tag, crows):
    d = np.array([c["dev_deg"] for c in crows])
    edges = np.arange(-30, 31, 2.0)
    h = np.histogram(np.clip(d, -29.9, 29.9), edges)[0] if len(d) else np.zeros(len(edges) - 1)
    return [dict(run=tag, lo=edges[k], hi=edges[k + 1], count=int(h[k]))
            for k in range(len(h))]


# ---------------------------------------------------------------------- probe
def cmd_probe(args):
    t0 = time.time()
    st = load_start(args.runs)
    box = json.loads(args.box) if args.box else None
    fg = S.upsample(st, args.factor, MARGIN * args.factor // FACTOR,
                    sigma=SIGMA * args.factor / FACTOR, box=box)
    G1 = int(st.quats.shape[0])
    tb = tables_for("A", args.runs, G1)
    cfg = t3_config("probe", fg.spacing, "A", args.workers, write_labels=False)
    run = T3Run(cfg, fg.labels, tb, st.quats, fg.origin)
    grains0 = int((run.sim.vol > 0.5).sum())
    t_build = time.time() - t0
    ts = []
    for k in range(args.steps):
        t1 = time.time()
        run.step()
        ts.append(time.time() - t1)
    t1 = time.time()
    run._snapshot(0)
    t_snap = time.time() - t1
    res = dict(factor=args.factor, box=box, shape=list(fg.labels.shape),
               voxels=int(fg.labels.size), mask_voxels=int((fg.labels > 0).sum()),
               grains=grains0, grains_after=int((run.sim.vol > 0.5).sum()), dt_min=run.sim.dt,
               steps=args.steps, step_s_mean=float(np.mean(ts[1:])), step_s=ts,
               snapshot_s=t_snap, rms_disp_um=run.rms_disp() / UM, build_s=t_build,
               peak_gb=peak_gb(), workers=args.workers)
    print(json.dumps(res))
    with open(args.results / "t3a_probe.jsonl", "a") as fh:
        fh.write(json.dumps(res) + "\n")


# ---------------------------------------------------------------------- gate
def cmd_gate(args):
    r = args.results
    g = dict(tolerances=TOL)
    start = json.loads((r / "t3a_start.json").read_text())
    g["t1"] = dict(grains=start["start"]["grains"],
                   filled_fraction=start["start"]["filled_fraction_of_mask"],
                   A=start["A"]["measured_grid"]["classes"],
                   B=start["B"]["measured_grid"]["classes"])
    t2 = {}
    eq = T2.read_csv(r / "t3a_equal.csv")
    last = eq[-1]
    t2["equal_angle_mean_dev_deg"] = abs(float(last["angle_mean"]) - 120)
    t2["equal_angle_rms_deg"] = float(last["angle_rms_dev"])
    t2["equal_pass"] = bool(t2["equal_angle_mean_dev_deg"] <= TOL["angle_mean_deg"]
                            and t2["equal_angle_rms_deg"] <= TOL["angle_rms_deg"])
    for tag in args.tags:
        states = T2.read_csv(r / f"t3a_{tag}_states.csv")
        d = {}
        d["volume_max_rel"] = max(max(abs(float(s["volume_direct_rel_err"])),
                                      abs(float(s["volume_ledger_rel_err"]))) for s in states)
        d["exterior_changed"] = sum(int(s["exterior_changed"]) for s in states)
        d["contact_mean_deg"] = [float(s["contact_mean_deg"]) for s in states]
        d["contact_median_abs_deg"] = [float(s["contact_median_abs_deg"]) for s in states]
        d["contact_rms_deg"] = [float(s["contact_rms_deg"]) for s in states]
        d["angle_mean_dev_deg"] = [abs(float(s["angle_mean"]) - 120) for s in states]
        d["triangle_violations"] = sum(int(s["triangle_violations"]) for s in states)
        d["grains"] = [int(s["grains"]) for s in states]
        d["grains_core"] = [int(s["grains_core"]) for s in states]
        d["pass_volume"] = d["volume_max_rel"] < TOL["volume_rel"]
        d["pass_wall"] = d["exterior_changed"] == 0
        d["pass_contact"] = bool(max(abs(x) for x in d["contact_mean_deg"])
                                 <= TOL["contact_mean_deg"]
                                 and max(d["contact_median_abs_deg"])
                                 <= TOL["contact_median_abs_deg"])
        if (r / f"t3a_{tag}_mobility.csv").exists():
            mob = T2.read_csv(r / f"t3a_{tag}_mobility.csv")
            cl = {m["name"]: float(m["ratio"]) for m in mob if m["group"] == "class"}
            allr = [float(m["ratio"]) for m in mob if m["group"] == "all"][0]
            d["class_slope_over_assigned"] = cl
            d["class_slope_over_all_face"] = {k: v / allr for k, v in cl.items()}
            d["pass_class_slopes"] = all(abs(v - 1) <= TOL["class_slope"] for v in cl.values())
            her = T2.read_csv(r / f"t3a_{tag}_herring.csv")
            bins = [abs(float(h["error_deg"])) for h in her          # every bin, not the total
                    if not (float(h["expected_lo"]) == 90 and float(h["expected_hi"]) == 160)]
            d["herring_worst_bin_deg"] = max(bins)
            d["pass_herring"] = d["herring_worst_bin_deg"] <= TOL["herring_bin_deg"]
        run = json.loads((r / f"t3a_{tag}_run.json").read_text())
        d["wall_h"] = run["wall_s_total"] / 3600
        d["wall_h_sim"] = run["wall_s_sim"] / 3600
        d["peak_gb"] = run["peak_gb_total"]
        d["pass_cost"] = d["wall_h"] <= TOL["wall_hours"] and d["peak_gb"] <= TOL["peak_gb"]
        d["pass_grains"] = min(d["grains_core"]) >= TOL["grains_min"]
        t2[tag] = d
    g["runs"] = t2
    ref = {}
    for f in sorted(r.glob("t3a_refine_?.csv")):
        rows = T2.read_csv(f)
        ref[f.stem] = [{k: rw[k] for k in ("state", "n", "dx_um", "faces_matched",
                                           "disp_rel_rms", "disp_rms_um", "velocity_rel_rms",
                                           "velocity_faces", "curvature_rel_rms",
                                           "area_rel_rms")} for rw in rows]
    g["t3_refine"] = ref
    write_json(r / "t3a_gate.json", g)
    print(json.dumps(g, indent=1, default=float))


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=["start", "probe", "equal", "refine", "run", "gate"])
    ap.add_argument("--runs", type=Path, default=ROOT / "runs" / "t3a")
    ap.add_argument("--results", type=Path, default=ROOT / "docs" / "boundary_motion" / "results")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--tag", choices=["A", "B", "C", "A2"], default="A")
    ap.add_argument("--start", type=Path, default=None,
                    help="directory holding start/ (default --runs); A2 uses runs/t3a")
    ap.add_argument("--tags", nargs="+", default=["A", "B"])
    ap.add_argument("--states", type=int, default=6)
    ap.add_argument("--factor", type=int, default=FACTOR)
    ap.add_argument("--box", default=None, help="JSON [[z0,z1],[y0,y1],[x0,x1]] measured voxels")
    ap.add_argument("--steps", type=int, default=6)
    ap.add_argument("--refine-tag", choices=["A", "B", "C"], default="A")
    args = ap.parse_args()
    args.runs.mkdir(parents=True, exist_ok=True)
    args.results.mkdir(parents=True, exist_ok=True)
    dict(start=cmd_start, probe=cmd_probe, equal=cmd_equal, refine=cmd_refine, run=cmd_run,
         gate=cmd_gate)[args.command](args)


if __name__ == "__main__":
    main()
