"""M1b step 3: measure T2 aniso with the frozen design (run once, after the freeze commit).

Per placement of frozen_config.json (random sub-voxel shift, centre sampling, h = 4 um,
periodic sampling as M1): every arm of `ggm.motion.m1.indicators.measure_sequence` on states
0-4. Output: runs/m1b/t2_p{seed}.pkl.

    uv run --group dev python -W ignore scripts/boundary_motion/m1b/measure_m1b.py
"""
from __future__ import annotations

import argparse
import json
import os
import pickle
import time
from multiprocessing import Pool
from pathlib import Path

from ggm.motion.groundtruth import load_state
from ggm.motion.m1.indicators import measure_sequence
from ggm.motion.m1.measure import measure_volumes

HERE = Path(__file__).resolve().parent


def task(args):
    t2, seed, states_k, h, out = args
    t0 = time.perf_counter()
    states = [load_state(Path(t2) / f"t2_aniso_s{k}") for k in states_k]
    vols = measure_volumes(states, seed, h)
    m = measure_sequence(vols, seed)
    with open(Path(out) / f"t2_p{seed}.pkl", "wb") as fh:
        pickle.dump(m, fh)
    return seed, time.perf_counter() - t0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--t2", default="runs/t2/aniso")
    ap.add_argument("--out", default="runs/m1b")
    ap.add_argument("--config", default=str(HERE / "frozen_config.json"))
    args = ap.parse_args()
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    cfg = json.loads(Path(args.config).read_text())
    Path(args.out).mkdir(parents=True, exist_ok=True)
    jobs = [(args.t2, s, cfg["t2_states"], cfg["h_um"] * 1e-3, args.out)
            for s in cfg["t2_placements"]]
    with Pool(min(3, len(jobs))) as pool:
        for seed, wall in pool.imap_unordered(task, jobs):
            print(f"placement {seed}: {wall:.0f} s", flush=True)


if __name__ == "__main__":
    main()
