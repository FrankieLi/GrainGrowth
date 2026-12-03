"""M1b step 1: measure the exact beds (no T2 here; blind design, PLAN M1b).

Beds, all at h = 4 um cubic, centre sampling, random sub-voxel shifts:
- T0 caps (`capbed.CapSpec`): spherical cap on a plane, rim angle set by the offset (not
  120 degrees); R/h 2.5-16, d/R -0.6 to 0.7, plus small caps (A / h^2 4-30), 2 placements.
- T0 double bubbles (`capbed.BubbleSpec`): three spherical caps meeting at 120 degrees;
  r1/h 1.5-11, r2/r1 1-3, 2 placements.
- T1v driven Voronoi cluster (6 states), placements 3, 4, 5.
- T1g GBPD bed (6 states, periodic, wrap-around faces), placements 3, 4.
Every arm of `ggm.motion.m1.indicators` is measured; truth face curvature, area and (for the
sequences) displacement are attached. Output: runs/m1b/calib.pkl.

    uv run --group dev python -W ignore scripts/boundary_motion/m1b/calibrate_m1b.py
"""
from __future__ import annotations

import argparse
import os
import pickle
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from ggm.motion.groundtruth import load_state
from ggm.motion.m1 import capbed as C
from ggm.motion.m1.indicators import measure_sequence, state_indicators
from ggm.motion.vexp import VirtualExperiment

UM = 1e-3
H = 4 * UM
CAP_RH = (2.5, 3, 4, 5, 6, 8, 11, 16)
CAP_D = (-0.6, -0.3, 0.0, 0.4, 0.7)
CAP_SMALL = ((4, -0.95), (4, -0.9), (4, -0.8), (8, -0.95), (8, -0.9), (16, -0.97),
             (16, -0.93), (2, 0.0), (2, -0.5))   # small faces (A / h^2 about 4-30)
BUB_RH = (1.5, 2, 2.5, 3, 4, 5, 6, 8, 11)
BUB_RATIO = (1.0, 1.4, 2.0, 3.0)
EXACT_PLACEMENTS = (0, 1)
SEQ = {"t1v": ("runs/t1v/voronoi_driven", "voronoi_driven_s{k}", 6, (3, 4, 5)),
       "t1g": ("runs/t1g/gt", "gbpd_s{k}", 6, (3, 4))}


def exact_task(args):
    kind, a, b, place = args
    rng = np.random.default_rng([2026, int(a * 10), int(b * 10 + 100), place,
                                 0 if kind == "cap" else 1])
    if kind == "cap":
        spec, box = C.random_spec(a * H, b, rng), C.BOX
    else:
        spec, box = C.random_bubble(a * H, b, rng), C.BUBBLE_BOX
    vol = C.measure_spec(spec, H, rng.uniform(0, 1, 3) * H, box)
    rec, _ = state_indicators(vol, seed=place)
    return dict(kind=kind, a=a, b=b, place=place, truth=spec.truth(), rec=rec,
                spec=spec.__dict__)


def seq_task(args):
    bed, seed = args
    d, pat, n, _ = SEQ[bed]
    states = [load_state(Path(d) / pat.format(k=k)) for k in range(n)]
    shift = tuple(np.random.default_rng([13, seed]).uniform(0, 1, 3) * H)
    dom = states[0].domain
    if bed == "t1g":
        from ggm.motion import gbpd as G
        VE = G.exact_experiment_class()
    else:
        VE = VirtualExperiment
    vols = [VE.covering(dom["lo"], dom["hi"], H, sampling="centre", rigid_shift=shift,
                        seed=10_000 * seed + k).run(st) for k, st in enumerate(states)]
    m = measure_sequence(vols, seed)
    truth = [dict(pair=st.faces.pair, kappa=st.faces.curvature, area=st.faces.area,
                  disp=st.faces.displacement, time=st.time,
                  grain_id=st.grains.grain_id, grain_vol=st.grains.volume,
                  grain_rate=st.grains.volume_rate) for st in states]
    return dict(bed=bed, seed=seed, meas=m, truth=truth)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="runs/m1b/calib.pkl")
    ap.add_argument("--procs", type=int, default=3)
    args = ap.parse_args()
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    t0 = time.perf_counter()
    jobs = [("cap", r, d, p) for r in CAP_RH for d in CAP_D for p in EXACT_PLACEMENTS]
    jobs += [("cap", r, d, p) for r, d in CAP_SMALL for p in EXACT_PLACEMENTS]
    for r in BUB_RH:
        for q in BUB_RATIO:
            r2 = r * q
            span = r + np.sqrt(r ** 2 + r2 ** 2 - r * r2) + r2
            if span * H < 0.85 * C.BUBBLE_BOX:
                jobs += [("bubble", r, q, p) for p in EXACT_PLACEMENTS]
    seq = [(b, s) for b, v in SEQ.items() for s in v[3]]
    with Pool(args.procs) as pool:
        rs = pool.map_async(seq_task, seq)
        ex = pool.map(exact_task, jobs, chunksize=2)
        sq = rs.get()
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "wb") as fh:
        pickle.dump(dict(exact=ex, seq=sq, wall=time.perf_counter() - t0), fh)
    print(f"{len(ex)} exact configs, {len(sq)} sequences, {time.perf_counter() - t0:.0f} s")


if __name__ == "__main__":
    main()
