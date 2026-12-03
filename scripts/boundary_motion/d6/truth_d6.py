"""D6 reference: grain MS terms on T2's own fine labels (run after the freeze, with the T2
measurement; it is the reference of clause b, not an estimator).

Per T2 aniso state: the frozen truth operator (unscaled voxel arm on the 1 um periodic fine
labels: 2 pi L candidate and E cell from frozen_config.json `truth_operator`), the grain
volume and instantaneous volume rate of the state, and the composition of every grain's faces
from the state's face table (area per class, area-weighted assigned M gamma).
Output: runs/d6/t2_truth.pkl.

    uv run --group dev python -W ignore scripts/boundary_motion/d6/truth_d6.py
"""
from __future__ import annotations

import argparse
import json
import os
import pickle
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from ggm.motion import d6
from ggm.motion.groundtruth import load_state

HERE = Path(__file__).resolve().parent


def task(args):
    path, cfg = args
    t0 = time.perf_counter()
    st = load_state(path)
    h = float(st.fine.spacing[0])
    to = cfg["truth_operator"]
    cell = int(to["E"]["candidate"][1:])
    g = d6.grain_terms_vox(st.fine.labels, h, sigmas=cfg["voxel"]["sigmas"], cells=[cell],
                           periodic=True)
    L = np.array([d6.L_candidates({s: g["w"][s][q] for s in g["w"]})[to["L"]["candidate"]]
                  for q in range(len(g["grain_id"]))])
    E = g["E"][cell]
    vol = dict(zip(st.grains.grain_id.tolist(), st.grains.volume.tolist()))
    rate = dict(zip(st.grains.grain_id.tolist(), st.grains.volume_rate.tolist()))
    f = st.faces
    mg = f.M * f.gamma
    ncls = 3
    comp, amix, atot = {}, {}, {}
    for (a, b), A, c, m in zip(f.pair, f.area, f.cls, mg):
        for gg in (int(a), int(b)):
            comp.setdefault(gg, np.zeros(ncls))
            if 0 <= c < ncls:
                comp[gg][c] += A
            amix[gg] = amix.get(gg, 0.0) + A * m
            atot[gg] = atot.get(gg, 0.0) + A
    gid = g["grain_id"]
    out = dict(state=st.state_id, time=float(st.time), grain_id=gid, two_pi_L=L, E=E,
               V=np.array([vol.get(int(i), np.nan) for i in gid]), V_count=g["V"],
               rate=np.array([rate.get(int(i), np.nan) for i in gid]), area=g["area"],
               comp=np.array([comp.get(int(i), np.zeros(ncls)) for i in gid]),
               mg_assigned=np.array([amix.get(int(i), np.nan) / atot.get(int(i), np.nan)
                                     for i in gid]),
               events=[e for e in st.events if e.get("type") == "grain_vanish"],
               wall=time.perf_counter() - t0)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--t2", default="runs/t2/aniso")
    ap.add_argument("--out", default="runs/d6/t2_truth.pkl")
    ap.add_argument("--config", default=str(HERE / "frozen_config.json"))
    args = ap.parse_args()
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    cfg = json.loads(Path(args.config).read_text())
    jobs = [(Path(args.t2) / f"t2_aniso_s{k}", cfg) for k in cfg["t2_states"]]
    with Pool(3) as pool:
        res = pool.map(task, jobs, chunksize=1)
    Path(args.out).write_bytes(pickle.dumps(res))
    print("truth states", [(r["state"], len(r["grain_id"]), round(r["wall"])) for r in res])


if __name__ == "__main__":
    main()
