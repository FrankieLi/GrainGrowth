"""Driver of a T2 run: stepping, per-face ledger, snapshots as groundtruth states.

Per step the simulator returns the volume each phase handed to each other phase. For face
(i, j), i < j, the net volume that went from j to i is the volume the face swept toward i
(positive when i grows, D-N23). The face-mean normal displacement over an interval is the
time integral of (swept volume rate) / (face area), the T1 convention (D-N32). The area in
that integral is the per-step count of voxel faces between the two labels times the face's
ratio (L1-corrected area) / (count), measured at the snapshots on both ends of the interval.

A snapshot is taken when the area-weighted RMS face displacement since the last one reaches
`target_disp` (v dt / h near 1). Face velocities and grain volume rates are centred: the mean
over `2 * half_window` steps around the snapshot, so a state is finished `half_window` steps
after its time.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field, asdict
from pathlib import Path

import numpy as np

from ..groundtruth import FaceTable, FineLabels, Grains, GroundTruthState, save_state
from ..properties import PropertyModel
from . import measure
from .setup import orientations, pair_tables, voronoi_labels
from .sim import ThresholdDynamics


@dataclass
class RunConfig:
    name: str = "t2"
    n: int = 320                       # fine grid, voxels per side
    dx: float = 0.8e-3                 # fine spacing, mm
    n_grains: int = 600                # Voronoi seeds
    seed: int = 0
    model: dict | None = None          # property-model JSON; None = one mobility, one energy
    m_iso: float = 1.0e-6              # M gamma without a model, mm^2 per time unit
    m_lo: float | None = None          # mobility range of the kernels (None: from the pairs)
    m_hi: float | None = None
    texture: dict | None = None
    s_min: float = 1.5                 # narrow Gaussian std, fine voxels
    relax_steps: int = 4               # steps before state 0 (Voronoi corners relax)
    relax_until_grains: int | None = None    # or: coarsen until this many grains are left
    n_states: int = 6
    target_disp: float = 4.0e-3        # RMS face displacement per interval, mm
    max_interval_steps: int = 400
    fixed_interval_steps: int | None = None   # snapshot every k steps instead of by target
    half_window: int = 2
    s_m: float = 2.0                   # measurement Gaussian std, fine voxels
    time_unit: str = "min"
    workers: int = 3
    write_labels: bool = True
    exterior: bool = False             # label 0 is a fixed exterior with neutral wetting (T3a)


@dataclass
class _Pending:
    index: int
    time: float
    steps: int
    labels: np.ndarray | None
    table: dict
    ratio: dict
    disp: np.ndarray | None
    dt: float | None
    events: list
    countdown: int
    extra: dict = field(default_factory=dict)


class Run:
    def __init__(self, cfg: RunConfig, labels: np.ndarray | None = None,
                 tables: dict | None = None, quats: np.ndarray | None = None):
        self.cfg = cfg
        if labels is None:
            labels, _ = voronoi_labels(cfg.n, cfg.n_grains, cfg.seed, cfg.workers)
        G = int(labels.max())
        self.quats = orientations(G, cfg.seed + 1, cfg.texture) if quats is None else quats
        self.model = PropertyModel.from_dict(cfg.model) if cfg.model else None
        self.tables = tables or pair_tables(self.quats, self.model, cfg.seed + 2, cfg.m_iso)
        self.sim = ThresholdDynamics(labels, self.tables["m"], self.tables["gamma"], dx=cfg.dx,
                                     s_min=cfg.s_min, m_lo=cfg.m_lo, m_hi=cfg.m_hi,
                                     workers=cfg.workers, exterior=cfg.exterior)
        G1 = G + 1
        self.G1 = G1
        self.nadj = self.sim.naive_adjacency()
        self.dnaive = np.zeros((G1, G1))        # sum over steps of swept / naive count (voxels)
        self.swept = np.zeros((G1, G1))         # net swept volume over the interval (voxels)
        self.lost = 0.0                         # swept volume between labels with no shared face
        self.window = []                        # last steps: (swept / count, volumes)
        self.last_seen = np.where(self.nadj > 0, 0.0, np.nan)
        self.first_seen = self.last_seen.copy()
        self.death = {}                         # grain -> time it vanished
        self.history = []                       # per step: time, grains, mean R, mean R^2 ...
        self.vol_history = [(0.0, self.sim.vol.copy())]
        self.prev = None                        # last finished snapshot (_Pending)
        self.pending = None
        self.states = []                        # light summaries of finished states
        self.t0 = 0.0
        self.interval_steps = 0

    # ------------------------------------------------------------------ stepping
    def step(self):
        sim = self.sim
        alive_before = sim.alive.copy()
        T = sim.step()
        S = T.T - T                              # S[i, j]: net volume j -> i
        nadj = self.sim.naive_adjacency()
        nbar = 0.5 * (nadj + self.nadj)
        self.nadj = nadj
        with np.errstate(divide="ignore", invalid="ignore"):
            q = np.where(nbar > 0, S / nbar, 0.0)
        self.lost += float(np.abs(S[nbar == 0]).sum()) / 2
        self.dnaive += q
        self.swept += S
        self.window.append((q, sim.vol.copy()))
        if len(self.window) > 2 * self.cfg.half_window + 1:
            self.window.pop(0)
        t = sim.t - self.t0
        seen = nadj > 0
        self.first_seen[seen & np.isnan(self.first_seen)] = t
        self.last_seen[seen] = t
        gone = alive_before & ((sim.vol < 0.5) | ~sim.alive)
        for g in np.flatnonzero(gone):
            self.death.setdefault(int(g), t)
        self.vol_history.append((t, sim.vol.copy()))
        v = sim.vol[sim.vol > 0.5] * sim.dx ** 3
        r = (3 * v / (4 * np.pi)) ** (1 / 3)
        self.history.append(dict(step=sim.n_steps, time=t, grains=int(len(v)),
                                 mean_r=float(r.mean()), mean_r2=float((r ** 2).mean()),
                                 mean_v=float(v.mean())))
        self.interval_steps += 1

    def rms_disp(self) -> float:
        """Area-weighted RMS face displacement since the last snapshot (length units), with
        area = naive count / 1.5 until the snapshot measures it."""
        w = np.triu(self.nadj, 1)
        d = 1.5 * np.triu(self.dnaive, 1) * self.sim.dx
        s = w.sum()
        return float(np.sqrt((w * d * d).sum() / s)) if s > 0 else 0.0

    # ------------------------------------------------------------------ snapshots
    def _snapshot(self, index: int, extra_fn=None) -> _Pending:
        sim, cfg = self.sim, self.cfg
        rec = measure.face_records(sim, cfg.s_m)
        tab = measure.face_table(sim, rec)
        ratio = {(int(a), int(b)): float(r) for (a, b), r
                 in zip(tab["pair"], tab["area"] / tab["naive"])}
        disp, dt, events = None, None, []
        t = sim.t - self.t0
        if self.prev is not None:
            dt = t - self.prev.time
            disp = np.full(len(tab["pair"]), np.nan)
            for k, (a, b) in enumerate(tab["pair"]):
                r0 = self.prev.ratio.get((int(a), int(b)))
                r1 = ratio[(int(a), int(b))]
                rb = r1 if r0 is None else 0.5 * (r0 + r1)
                disp[k] = self.dnaive[a, b] / rb * sim.dx
            events = self._events(tab, ratio, t)
        p = _Pending(index=index, time=t, steps=sim.n_steps,
                     labels=sim.l1.copy() if cfg.write_labels else None, table=tab, ratio=ratio,
                     disp=disp, dt=dt, events=events, countdown=cfg.half_window)
        p.extra["swept"] = np.array([self.swept[a, b] for a, b in tab["pair"]])
        p.extra["lost"] = self.lost
        p.extra["interval_steps"] = self.interval_steps
        tl = measure.triple_lengths(measure.triple_plaquettes(sim.l1), sim.G, sim.shape)
        p.extra["triples"] = int(len(tl["triples"]))
        p.extra["triangle_violations"] = sim.triangle_violations(tl["triples"])
        if extra_fn is not None:
            p.extra["user"] = extra_fn(self, rec, tab)
        self.dnaive[:] = 0
        self.swept[:] = 0
        self.lost = 0.0
        self.interval_steps = 0
        return p

    def _events(self, tab, ratio, t) -> list:
        """Faces and grains that vanished or appeared since the previous state."""
        sim, tb = self.sim, self.tables
        now = set(ratio)
        before = self.prev.ratio
        prev_area = {(int(a), int(b)): float(ar) for (a, b), ar
                     in zip(self.prev.table["pair"], self.prev.table["area"])}
        ev = []
        for g, tg in sorted(self.death.items()):
            if tg > self.prev.time:
                ev.append(dict(type="grain_vanish", time=tg, grain=g))
        for (a, b) in sorted(set(before) - now):
            dead = [g for g in (a, b) if g in self.death]
            ev.append(dict(type="face_vanish", time=float(self.last_seen[a, b]), pair=[a, b],
                           cause="grain_vanish" if dead else "neighbour_switch",
                           area_prev=prev_area[(a, b)] * sim.dx ** 2,
                           M_gamma=float(sim.m_tab[a, b]), gamma=float(sim.gamma_tab[a, b]),
                           cls=int(tb["cls"][a, b])))
        for (a, b) in sorted(now - set(before)):
            ev.append(dict(type="face_appear", time=float(self.first_seen[a, b])
                           if self.first_seen[a, b] > self.prev.time else t, pair=[a, b]))
            self.first_seen[a, b] = np.nan
        for (a, b) in set(before) - now:
            self.first_seen[a, b] = self.first_seen[b, a] = np.nan
        return ev

    def _finish(self, p: _Pending, out_dir=None) -> dict:
        """Centred rates, then the state (written if out_dir is given)."""
        sim, cfg = self.sim, self.cfg
        dx = sim.dx
        tab = p.table
        pair = tab["pair"]
        nsteps = len(self.window) - 1 if len(self.window) > 1 else 1
        qsum = sum(w[0] for w in self.window[-nsteps:])
        span = nsteps * sim.dt
        vel = np.array([qsum[a, b] / p.ratio[(int(a), int(b))] for a, b in pair]) * dx / span
        dvol = (self.window[-1][1] - self.window[-1 - nsteps][1]) * dx ** 3 / span \
            if len(self.window) > 1 else np.zeros(self.G1)
        ids = np.flatnonzero(np.bincount(pair.ravel(), minlength=self.G1) > 0) \
            if p.labels is None else np.unique(p.labels)
        ids = ids[ids > 0]                      # label 0 is the exterior (T3a), never a grain
        vol_at = self._vol_at(p.time)
        faces = FaceTable.empty_like_pairs(pair)
        faces.area[:] = tab["area"] * dx ** 2
        faces.velocity[:] = vel
        faces.curvature[:] = tab["kappa"] / dx
        if p.disp is not None:
            faces.displacement[:] = p.disp
        m = sim.m_tab[pair[:, 0], pair[:, 1]]
        gam = sim.gamma_tab[pair[:, 0], pair[:, 1]]
        faces.M[:] = m / gam
        faces.gamma[:] = gam
        faces.cls[:] = self.tables["cls"][pair[:, 0], pair[:, 1]]
        faces.plane[:] = tab["plane"]
        grains = Grains(grain_id=ids.astype(np.int64), volume=vol_at[ids] * dx ** 3,
                        volume_rate=dvol[ids], quat=self.quats[ids])
        fine = FineLabels()
        if p.labels is not None:
            fine = FineLabels(labels=p.labels, spacing=np.full(3, dx), origin=np.full(3, dx / 2))
        notes = dict(source="ggm.motion.t2", periodic=not cfg.exterior, config=_cfg_json(cfg),
                     kernel=dict(s_alpha=sim.s_a, s_beta=sim.s_b, dt=sim.dt, m_lo=sim.m_lo,
                                 m_hi=sim.m_hi, pairs_clipped=sim.n_clipped,
                                 single=bool(sim.single)),
                     steps=p.steps, interval_steps=p.extra["interval_steps"],
                     rate_window_steps=nsteps, measure_sigma_vox=cfg.s_m,
                     swept_unassigned_mm3=p.extra["lost"] * dx ** 3,
                     face_swept_mm3=(p.extra["swept"] * dx ** 3).tolist(),
                     face_curvature_valid_fraction=np.round(tab["valid_frac"], 4).tolist(),
                     face_curvature_all=(tab["kappa_all"] / dx).tolist(),
                     slot_overflow=sim.overflow, triple_lines=p.extra["triples"],
                     kernel_mass_margin=sim.mass_margin,
                     kernel_triangle_violations=p.extra["triangle_violations"])
        sid = f"{cfg.name}_s{p.index}"
        st = GroundTruthState(
            state_id=sid, time=float(p.time), faces=faces, grains=grains, fine=fine,
            time_unit=cfg.time_unit, prev_state=self.prev_id if p.index > 0 else None, dt=p.dt,
            domain={"lo": [0.0, 0.0, 0.0], "hi": [n * dx for n in sim.shape]},
            property_model=cfg.model, events=p.events, notes=json.dumps(notes, default=float))
        if out_dir is not None:
            save_state(st, Path(out_dir) / sid)
        self.prev_id = sid
        summ = dict(state_id=sid, index=p.index, time=p.time, dt=p.dt, steps=p.steps,
                    faces=faces, grains=grains, events=p.events, valid_frac=tab["valid_frac"],
                    naive=tab["naive"], kappa_all=tab["kappa_all"] / dx,
                    swept=p.extra["swept"] * dx ** 3, user=p.extra.get("user"),
                    lost=p.extra["lost"] * dx ** 3, interval_steps=p.extra["interval_steps"],
                    triples=p.extra["triples"],
                    triangle_violations=p.extra["triangle_violations"])
        p.labels = None
        return summ, st

    def _vol_at(self, t):
        for tt, v in reversed(self.vol_history):
            if abs(tt - t) < 1e-9 * max(1.0, abs(t)) + 1e-12:
                return v
        raise KeyError(t)

    # ------------------------------------------------------------------ main loop
    def run(self, out_dir=None, extra_fn=None, log=None, keep_states: bool = False):
        """Relax, then step until `n_states` states are finished. Returns the summaries (one
        dict per state: faces, grains, events, ...). `extra_fn(run, records, table)` is called
        at every snapshot and its result kept under "user"."""
        cfg, sim = self.cfg, self.sim
        if out_dir is not None:
            Path(out_dir).mkdir(parents=True, exist_ok=True)
        k = 0
        while k < cfg.relax_steps or (cfg.relax_until_grains is not None
                                      and int((sim.vol > 0.5).sum()) > cfg.relax_until_grains):
            self.step()
            k += 1
        self.relaxed_steps = k
        # time zero is state 0
        self.t0 = sim.t
        self.history = [dict(h, time=h["time"] - self.t0) for h in self.history]
        self.vol_history = [(t - self.t0, v) for t, v in self.vol_history]
        self.last_seen = np.where(self.nadj > 0, 0.0, np.nan)
        self.first_seen = self.last_seen.copy()
        self.death = {}
        self.dnaive[:] = 0
        self.swept[:] = 0
        self.lost = 0.0
        self.interval_steps = 0
        self.prev_id = None
        self.kept = []
        index = 0
        self.pending = self._snapshot(0, extra_fn)
        while True:
            self.step()
            if self.pending is not None:
                self.pending.countdown -= 1
                if self.pending.countdown <= 0:
                    summ, st = self._finish(self.pending, out_dir)
                    self.states.append(summ)
                    if keep_states:
                        self.kept.append(st)
                    if log:
                        log(f"state {summ['index']} t={summ['time']:.4g} steps={summ['steps']} "
                            f"grains={len(summ['grains'].grain_id)} "
                            f"faces={len(summ['faces'].pair)}")
                    self.prev, self.pending = self.pending, None
                    index += 1
                    if index >= cfg.n_states:
                        break
            elif (self.interval_steps >= cfg.fixed_interval_steps
                  if cfg.fixed_interval_steps else
                  self.rms_disp() >= cfg.target_disp
                  or self.interval_steps >= cfg.max_interval_steps):
                self.pending = self._snapshot(index, extra_fn)
        return self.states


def _cfg_json(cfg: RunConfig) -> dict:
    d = asdict(cfg)
    d.pop("model")
    return d
