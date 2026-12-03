"""M1c step 3: measure T2 aniso with the frozen design (run once, after the freeze commit).

Per placement (random sub-voxel shift, centre sampling, h = 4 um, periodic sampling as M1b):
every arm of `ggm.motion.m1.indicators.measure_sequence` (M1c piece rule) on states 0-4.
Placements 11, 12, 13 of frozen_config.json; a placement whose measurement fails (exception,
including the mesher's 900 s timeout) is replaced by the next spare (14, then 15), decided
before any fit. The start time is written to runs/m1c/t2_measure_start.txt and the placements
used to runs/m1c/placements_used.json. Output: runs/m1c/t2_p{seed}.pkl.

    uv run --group dev python -W ignore scripts/boundary_motion/m1c/measure_m1c.py
"""
from __future__ import annotations

import argparse
import datetime
import json
import os
import pickle
import time
import traceback
from multiprocessing import Pool
from pathlib import Path

from ggm.motion.groundtruth import load_state
from ggm.motion.m1.indicators import measure_sequence
from ggm.motion.m1.measure import measure_volumes

HERE = Path(__file__).resolve().parent


def task(args):
    t2, seed, states_k, h, out = args
    t0 = time.perf_counter()
    try:
        states = [load_state(Path(t2) / f"t2_aniso_s{k}") for k in states_k]
        vols = measure_volumes(states, seed, h)
        m = measure_sequence(vols, seed)
        with open(Path(out) / f"t2_p{seed}.pkl", "wb") as fh:
            pickle.dump(m, fh)
        return seed, time.perf_counter() - t0, None
    except Exception:                      # noqa: BLE001 (any failure triggers a spare)
        return seed, time.perf_counter() - t0, traceback.format_exc(limit=3)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--t2", default="runs/t2/aniso")
    ap.add_argument("--out", default="runs/m1c")
    ap.add_argument("--config", default=str(HERE / "frozen_config.json"))
    args = ap.parse_args()
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    cfg = json.loads(Path(args.config).read_text())
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    start = datetime.datetime.now().astimezone().strftime("%Y-%m-%d %H:%M:%S %z")
    (out / "t2_measure_start.txt").write_text(start + "\n")
    print("start", start, flush=True)
    h = cfg["h_um"] * 1e-3
    want = list(cfg["t2_placements"])
    spares = list(cfg["t2_spares"])
    used, failed = [], {}
    pending = list(want)
    with Pool(3) as pool:
        while pending:
            jobs = [(args.t2, s, cfg["t2_states"], h, args.out) for s in pending]
            pending = []
            for seed, wall, err in pool.imap_unordered(task, jobs):
                if err is None:
                    used.append(seed)
                    print(f"placement {seed}: {wall:.0f} s", flush=True)
                else:
                    failed[seed] = "\n".join(err.strip().splitlines()[-5:])  # tail, H1
                    print(f"placement {seed} failed after {wall:.0f} s: {failed[seed]}",
                          flush=True)
                    if spares:
                        pending.append(spares.pop(0))
    used = sorted(used, key=lambda s: (want + cfg["t2_spares"]).index(s))
    (out / "placements_used.json").write_text(json.dumps(dict(
        start=start, used=used, failed=failed,
        end=datetime.datetime.now().astimezone().strftime("%Y-%m-%d %H:%M:%S %z")),
        indent=1) + "\n")
    print("used", used, "failed", failed)


if __name__ == "__main__":
    main()
