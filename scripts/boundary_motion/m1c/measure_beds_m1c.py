"""M1c step 1: re-measure the exact sequence beds (T1v placements 3-5, T1g placements 3-4)
with the M1c piece rule (mutual match whenever either side has more than one piece, far-landing
guard). Same placements, shifts and arms as M1b (`calibrate_m1b.seq_task`); no T2 here.
Output: runs/m1c/beds.pkl.

    uv run --group dev python -W ignore scripts/boundary_motion/m1c/measure_beds_m1c.py
"""
from __future__ import annotations

import os
import pickle
import sys
import time
from multiprocessing import Pool
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "m1b"))
from calibrate_m1b import SEQ, seq_task  # noqa: E402


def main():
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    t0 = time.perf_counter()
    jobs = [(b, s) for b, v in SEQ.items() for s in v[3]]
    with Pool(3) as pool:
        sq = pool.map(seq_task, jobs)
    out = Path("runs/m1c/beds.pkl")
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "wb") as fh:
        pickle.dump(dict(exact=[], seq=sq, wall=time.perf_counter() - t0), fh)
    print(f"{len(sq)} sequences, {time.perf_counter() - t0:.0f} s")


if __name__ == "__main__":
    main()
