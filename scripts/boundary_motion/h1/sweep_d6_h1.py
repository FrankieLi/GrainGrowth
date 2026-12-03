"""H1: D6 clause (b) under a sweep of truth operators (post hoc, reported beside the frozen
score; the estimate side is the frozen D6 configuration, unchanged).

Per T2 aniso state: the truth operator of truth_d6.py on the 1 um fine labels, for every
(L, E) in quad + c4 (frozen), quad + c3, quad + c2, q2 + c4, q2 + c2. One voxel pass per state
gives all five (cells 2, 3, 4). Then clause (b) of analyse_d6 (population, D rule, bootstrap
over grains) against each truth. Run on any T2 realization and its D6 measurement directory.

    uv run --group dev python -W ignore scripts/boundary_motion/h1/sweep_d6_h1.py \
        --t2 runs/h1/t2_aniso --meas runs/h1/d6 --out runs/h1/d6_sweep --tag new
"""
from __future__ import annotations

import argparse
import json
import os
import pickle
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "d6"))
import analyse_d6 as A6  # noqa: E402
import truth_d6 as T6  # noqa: E402

from ggm.motion import d6  # noqa: E402
from ggm.motion.groundtruth import load_state  # noqa: E402

OPS = (("quad", 4), ("quad", 3), ("quad", 2), ("q2", 4), ("q2", 2))
CFG_D6 = HERE.parent / "d6" / "frozen_config.json"


def task(args):
    path, cfg = args
    st = load_state(path)
    h = float(st.fine.spacing[0])
    g = d6.grain_terms_vox(st.fine.labels, h, sigmas=cfg["voxel"]["sigmas"], cells=[2, 3, 4],
                           periodic=True)
    # the rest of the record (V, rates, composition) exactly as truth_d6 builds it
    c4 = dict(cfg, truth_operator=dict(L=dict(candidate="quad"), E=dict(candidate="c4")))
    base = T6.task((path, c4))
    out = {}
    for Lc, cell in OPS:
        L = np.array([d6.L_candidates({s: g["w"][s][q] for s in g["w"]})[Lc]
                      for q in range(len(g["grain_id"]))])
        assert np.array_equal(g["grain_id"], base["grain_id"])
        out[(Lc, cell)] = dict(base, two_pi_L=L, E=g["E"][cell])
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--t2", required=True)
    ap.add_argument("--meas", required=True, help="D6 measurement dir (placements_used.json)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--config", default=str(CFG_D6))
    args = ap.parse_args()
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    cfg = json.loads(Path(args.config).read_text())
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    cache = out / f"truth_sweep_{args.tag}.pkl"
    if cache.exists():
        per_state = pickle.loads(cache.read_bytes())
    else:
        jobs = [(Path(args.t2) / f"t2_aniso_s{k}", cfg) for k in cfg["t2_states"]]
        with Pool(3) as pool:
            per_state = pool.map(task, jobs, chunksize=1)
        cache.write_bytes(pickle.dumps(per_state))
    meas_dir = Path(args.meas)
    used = json.loads((meas_dir / "placements_used.json").read_text())["used"]
    meas = [pickle.loads((meas_dir / f"t2_p{s}.pkl").read_bytes()) for s in used]
    h = meas[0]["h"]
    B = cfg["bootstrap"]
    rows_out = []
    for Lc, cell in OPS:
        truth = [ps[(Lc, cell)] for ps in per_state]
        rows, _ = A6.build_rows(meas, truth, cfg, h)
        brows = [r for r in rows if r["D_ok"]]
        sb = A6.clause_b_stats(brows)
        bb = A6.boot(brows, A6.clause_b_stats, B["draws"], B["seed"])
        ci = {k: [float(np.nanpercentile([x[k] for x in bb], q)) for q in (2.5, 97.5)]
              for k in ("median", "rms")}
        rows_out.append(dict(realization=args.tag, truth_L=Lc, truth_E=f"c{cell}",
                             frozen=(Lc, cell) == ("quad", 4), rows_D_ok=sb["n"],
                             grains_D_ok=len({r["grain"] for r in brows}),
                             median=sb["median"], median_lo=ci["median"][0],
                             median_hi=ci["median"][1], rms=sb["rms"], rms_lo=ci["rms"][0],
                             rms_hi=ci["rms"][1], within15=sb.get("within15", np.nan),
                             passed=bool(sb["n"] > 0 and abs(sb["median"]) <= 0.15
                                         and sb["rms"] <= 0.15)))
        print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in rows_out[-1].items()},
              flush=True)
    A6.write_csv(out / f"sweep_{args.tag}.csv", rows_out)


if __name__ == "__main__":
    main()
