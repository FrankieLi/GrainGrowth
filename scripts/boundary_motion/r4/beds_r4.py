"""R4 beds: label sources and face truth for the registration study.

Beds (fixed before any registration was scored; D-20261130-N93):

- `t0_saddle`: the T0 saddle (static, one face spanning the box; every rigid freedom is
  visible in its shape, unlike the T0 sphere, torus or cylinder, which hide rotations).
- `t1_four_grains`, `t1_voronoi`: T1 curvature-flow networks (4 and 9 grains, 256 um box).
- `t1v_voronoi_driven`: the T1v driven Voronoi cluster (9 grains).
- `cyl_anneal0`: Anneal0-like cylinder. A power (Laguerre) diagram of about 150 seeds (mean
  grain radius 28 um, so R/h about 7 at h = 4 um) clipped to a cylinder along z of radius
  120 um (Anneal0's 497 um scaled to the box); the measured z range (0 to 128 um) cuts the
  sample without an end face (seeds fill -48 to 176 um, so an axial shift brings in new
  material). The exterior radius wanders along z with a per-state random profile (rms 4% of
  the radius, Anneal0's +-40 um in 497 um), independent between states, so the exterior
  fixes only the axis (4 freedoms). Motion: driven, every weight changes by a normal draw,
  so face (i, j) translates by d = (dw_i - dw_j) / (2 |s_j - s_i|) along its normal (exact;
  the sign follows D-20261130-N23: positive when i grows), isotropic in expectation.

Every bed gives two label sources (state A, state B) in its own sample frame, the truth
face table {(i, j): (d_true, area)} of the interval and the grid box. Lengths in mm.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ggm.motion.analytic import label_fn
from ggm.motion.groundtruth import load_state
from ggm.motion.vexp import VirtualExperiment

UM = 1e-3
BEDS = ("t0_saddle", "t1_four_grains", "t1_voronoi", "t1v_voronoi_driven", "cyl_anneal0")
# post-hoc follow-up (D-20261130-N96), not part of the gate: the cylinder bed at twice the
# radius (same grain size, motion law and height), about 3.5 times the grains and faces
EXTRA_BEDS = ("cyl_anneal0_x2",)
ALL_BEDS = BEDS + EXTRA_BEDS

# cylinder bed constants
CYL_R = 120 * UM
CYL_H = 128 * UM
CYL_MARGIN = 28 * UM
CYL_SEED_Z = (-48 * UM, 176 * UM)
CYL_N_SEEDS = 150
CYL_MIN_DIST = 36 * UM
CYL_WANDER = 0.04            # rms of the exterior radius profile / radius
CYL_DW_SD = (3.6 * UM) * 2 * (56 * UM) / np.sqrt(2)   # weight change sd: rms d about 4 um


@dataclass
class Bed:
    name: str
    src_a: object             # callable points (N, 3) -> labels
    src_b: object
    lo: np.ndarray
    hi: np.ndarray
    truth: dict               # {(i, j): (d_true mm, area mm^2)}
    grain_ids: np.ndarray
    axis_bed: bool            # cylinder exterior present (R3 applies)


class FnExperiment(VirtualExperiment):
    """VirtualExperiment whose label source is a plain callable (no groundtruth file)."""
    fn = None

    def source(self, state):                       # noqa: D401 (overrides the static method)
        return self.fn


class _NoGrains:
    class grains:
        grain_id = np.zeros(0)
        quat = np.zeros((0, 4))
    state_id = "fn"
    time = 0.0


def measure(src, lo, hi, spacing, **kw):
    """vexp measurement of a callable source (centre sampling, no noise)."""
    v = VirtualExperiment.covering(lo, hi, spacing, sampling="centre", **kw)
    e = FnExperiment(**{k: getattr(v, k) for k in v.__dataclass_fields__})
    e.fn = src
    return e.run(_NoGrains)


# ---------------------------------------------------------------------- file beds
def _fine_src(state):
    return VirtualExperiment.source(state)


def _states(d: Path, g: str):
    files = sorted(d.glob(f"{g}_s*.json"), key=lambda p: int(p.stem.rsplit("s", 1)[1]))
    return [load_state(p.with_suffix("")) for p in files[:2]]


def load_bed(name: str, runs: Path) -> Bed:
    if name == "t0_saddle":
        man = json.loads((runs / "t0/gt/bed.json").read_text())
        st = load_state(man["saddle"]["states"][0])
        src = label_fn(st.analytic)
        dom = st.domain
        f = st.faces
        truth = {(int(a), int(b)): (0.0, float(ar)) for (a, b), ar in zip(f.pair, f.area)}
        return Bed(name, src, src, np.asarray(dom["lo"]), np.asarray(dom["hi"]), truth,
                   np.array([1, 2]), False)
    if name.startswith("t1"):
        d, g = {"t1_four_grains": ("t1/four_grains", "four_grains"),
                "t1_voronoi": ("t1/voronoi", "voronoi"),
                "t1v_voronoi_driven": ("t1v/voronoi_driven", "voronoi_driven")}[name]
        a, b = _states(runs / d, g)
        f = b.faces
        truth = {(int(p), int(q)): (float(dd), float(ar))
                 for (p, q), dd, ar in zip(f.pair, f.displacement, f.area)}
        gid = np.unique(f.pair)
        return Bed(name, _fine_src(a), _fine_src(b), np.asarray(a.domain["lo"]),
                   np.asarray(a.domain["hi"]), truth, gid, False)
    if name == "cyl_anneal0":
        return cylinder_bed(runs / "r4/beds")
    if name == "cyl_anneal0_x2":
        return cylinder_bed(runs / "r4/beds", scale=2)
    raise ValueError(name)


# ---------------------------------------------------------------------- cylinder bed
def _n_seeds(scale):
    """Seed count at the same density for a cylinder of radius scale * CYL_R."""
    if scale == 1:
        return CYL_N_SEEDS
    return int(round(CYL_N_SEEDS * ((scale * CYL_R + 20 * UM) / (CYL_R + 20 * UM)) ** 2))


def _seeds(rng, scale=1):
    pts = []
    rmax = scale * CYL_R + 20 * UM
    tries = 0
    while len(pts) < _n_seeds(scale) and tries < 200_000 * scale ** 2:
        tries += 1
        r = rmax * np.sqrt(rng.uniform())
        t = rng.uniform(0, 2 * np.pi)
        p = np.array([rng.uniform(*CYL_SEED_Z), r * np.sin(t), r * np.cos(t)])
        if all(np.linalg.norm(p - q) >= CYL_MIN_DIST for q in pts):
            pts.append(p)
    return np.array(pts)


def _wander(rng, radius=CYL_R):
    """Exterior radius offset profile along z: four sinusoids, rms CYL_WANDER * R."""
    lam = rng.uniform(20, 90, 4) * UM
    ph = rng.uniform(0, 2 * np.pi, 4)
    amp = rng.normal(0, 1, 4)
    amp *= CYL_WANDER * radius / np.sqrt((amp ** 2).sum() / 2)
    return lambda z: (amp[None] * np.sin(2 * np.pi * np.asarray(z)[:, None] / lam + ph)).sum(1)


def power_labels(seeds, w, wander, radius=CYL_R):
    step = max(1000, 7_500_000 // len(seeds))          # bounded chunk memory
    def f(p):
        p = np.asarray(p, float)
        out = np.zeros(len(p), np.int32)
        for s in range(0, len(p), step):
            q = p[s:s + step]
            d = ((q[:, None, :] - seeds[None]) ** 2).sum(-1) - w[None]
            lab = d.argmin(1).astype(np.int32) + 1
            r = np.sqrt(q[:, 1] ** 2 + q[:, 2] ** 2)
            lab[r >= radius + wander(q[:, 0])] = 0
            out[s:s + step] = lab
        return out
    return f


def _fine_areas(src, lo, hi, hf):
    """Face areas from a fine grid: shared voxel faces per pair / ||n||_1 (exact in
    expectation for planes), the normal from the seeds."""
    v = measure(src, lo, hi, hf)
    lab = v.labels
    cnt = {}
    for ax in range(3):
        a = np.moveaxis(lab, ax, 0)
        x, y = a[1:].ravel(), a[:-1].ravel()
        m = (x != y) & (x > 0) & (y > 0)
        lo_, hi_ = np.minimum(x[m], y[m]), np.maximum(x[m], y[m])
        key = lo_.astype(np.int64) * 100_000 + hi_
        u, c = np.unique(key, return_counts=True)
        for k, n in zip(u.tolist(), c.tolist()):
            cnt.setdefault(k, np.zeros(3))[ax] += n
    return {(k // 100_000, k % 100_000): c for k, c in cnt.items()}


def cylinder_bed(cache: Path, seed: int = 20261130, scale: int = 1) -> Bed:
    rng = np.random.default_rng(seed if scale == 1 else [seed, scale])
    radius = scale * CYL_R
    seeds = _seeds(rng, scale)
    w0 = np.zeros(len(seeds))
    dw = rng.normal(0, CYL_DW_SD, len(seeds))
    wa, wb = _wander(rng, radius), _wander(rng, radius)
    src_a = power_labels(seeds, w0, wa, radius)
    src_b = power_labels(seeds, w0 + dw, wb, radius)
    e = radius + CYL_MARGIN
    lo, hi = np.array([0.0, -e, -e]), np.array([CYL_H, e, e])
    cache.mkdir(parents=True, exist_ok=True)
    name = "cyl_anneal0" if scale == 1 else f"cyl_anneal0_x{scale}"
    cf = cache / f"{name}_truth.json"
    if cf.exists():
        rows = json.loads(cf.read_text())
    else:
        hf = 2 * UM
        ca, cb = _fine_areas(src_a, lo, hi, hf), _fine_areas(src_b, lo, hi, hf)
        rows = []
        for (i, j) in sorted(set(ca) & set(cb)):
            n = seeds[j - 1] - seeds[i - 1]
            L = np.linalg.norm(n)
            l1 = np.abs(n / L).sum()
            area = 0.5 * (ca[(i, j)].sum() + cb[(i, j)].sum()) * hf ** 2 / l1
            d = (dw[i - 1] - dw[j - 1]) / (2 * L)
            rows.append([int(i), int(j), float(d), float(area)])
        cf.write_text(json.dumps(rows))
    truth = {(r[0], r[1]): (r[2], r[3]) for r in rows}
    return Bed(name, src_a, src_b, lo, hi, truth, np.arange(1, len(seeds) + 1), True)
