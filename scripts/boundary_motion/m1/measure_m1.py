"""M1 step 1: measure the T2 anisotropic states with the S1 default arms, one placement per
process (placements 3, 4, 5; random sub-voxel shifts from their own stream, `measure.py`).

    uv run --group dev python -W ignore scripts/boundary_motion/m1/measure_m1.py --out runs/m1

Writes runs/m1/meas_p<seed>.pkl (about 2 min per placement, 3 at once on 3 cores).
"""
from __future__ import annotations

import argparse
import os
import pickle
from multiprocessing import Pool
from pathlib import Path

from ggm.motion.groundtruth import load_state
from ggm.motion.m1.measure import measure_sequence

PLACEMENTS = (3, 4, 5)


def task(args):
    seed, paths, out = args
    states = [load_state(p) for p in paths]
    m = measure_sequence(states, seed)
    with open(Path(out) / f"meas_p{seed}.pkl", "wb") as fh:
        pickle.dump(m, fh)
    return seed, m["wall"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--t2", default="runs/t2/aniso")
    ap.add_argument("--out", default="runs/m1")
    ap.add_argument("--jobs", type=int, default=3)
    args = ap.parse_args()
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    Path(args.out).mkdir(parents=True, exist_ok=True)
    paths = [str(Path(args.t2) / f"t2_aniso_s{k}") for k in range(5)]
    with Pool(args.jobs) as pool:
        for seed, wall in pool.imap_unordered(task, [(s, paths, args.out) for s in PLACEMENTS]):
            print(seed, {k: round(v) for k, v in wall.items()}, flush=True)


if __name__ == "__main__":
    main()
