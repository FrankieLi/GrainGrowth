"""T3b phase 1, step 3: throwaway states for the smoke test (never A, B or C).

A new small run with seed 61: the T3a start (runs/t3a/start, read only) on a sub-box of
measured voxels z 0-70, y 102-252, x 125-275 (600 um square, full height, walls on the cut
faces), upsampled to 2 um as T3a, orientations permuted among grains with seed 61 and pair
draws with seed 61 (T2 property model). Same kernels, settle and 4 um RMS schedule as T3a;
3 states (0, 1, 2). States in the I0 format under runs/t3b/smoke/states and the h = 4 um
virtual experiment on the measured grid (T3a `measured_volume`) under runs/t3b/smoke/vexp.

    uv run --group dev python -W ignore scripts/boundary_motion/t3b/smoke_run_t3b.py
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "scripts" / "boundary_motion" / "t3"))
import run_t3 as T3                                                    # noqa: E402
from ggm.motion.properties import PropertyModel                        # noqa: E402
from ggm.motion.t2.setup import pair_tables                            # noqa: E402
from ggm.motion.t3 import start as S                                   # noqa: E402
from ggm.motion.t3.run import T3Run, measured_volume                   # noqa: E402

SEED = 61
BOX = [[0, 70], [102, 252], [125, 275]]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--t3a", type=Path, default=ROOT / "runs" / "t3a")
    ap.add_argument("--out", type=Path, default=ROOT / "runs" / "t3b" / "smoke")
    ap.add_argument("--states", type=int, default=3)
    ap.add_argument("--workers", type=int, default=6)
    args = ap.parse_args()
    t0 = time.time()
    st = T3.load_start(args.t3a)
    q = S.permuted_quats(st.quats, SEED)
    fg = S.upsample(st, T3.FACTOR, T3.MARGIN, sigma=T3.SIGMA, box=BOX)
    lab = fg.labels
    g = np.unique(lab[lab > 0])
    model = PropertyModel.from_dict(T3.model_dict())
    G1 = int(lab.max()) + 1
    tb = pair_tables(q[:G1], model, SEED)
    cfg = T3.t3_config("t3b_smoke", fg.spacing, "S", args.workers, relax_steps=T3.SETTLE_STEPS,
                       n_states=args.states, write_labels=True, max_interval_steps=400)
    info = dict(realization="T3b smoke (throwaway)", box_measured_vox=BOX, perm_seed=SEED,
                pair_seed=SEED, factor=T3.FACTOR)
    run = T3Run(cfg, lab, tb, q, fg.origin, info)
    out = args.out
    states = run.run(out_dir=out / "states", log=lambda m: print(m, flush=True),
                     keep_states=True)
    t_sim = time.time() - t0
    (out / "vexp").mkdir(parents=True, exist_ok=True)
    for gst in run.kept:
        measured_volume(gst, T3.H).save(out / "vexp" / f"{gst.state_id}_h4.npz")
    rep = dict(box=BOX, seed=SEED, shape=list(lab.shape), grains_start=int(len(g)),
               grains=[len(s["grains"].grain_id) for s in states], steps=run.sim.n_steps,
               wall_s_sim=t_sim, wall_s=time.time() - t0, peak_gb=T3.peak_gb(),
               state_ids=[s.state_id for s in run.kept])
    (out / "smoke_run.json").write_text(json.dumps(rep, indent=1) + "\n")
    print(json.dumps(rep))


if __name__ == "__main__":
    main()
