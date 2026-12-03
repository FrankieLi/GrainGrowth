"""D6 step 3: measure T2 aniso with the frozen design (run once, after the freeze commit).

Per placement (random sub-voxel shift `m1.measure.placement_shift`, centre sampling, h = 4 um,
periodic sampling as M1b/M1c, estimators treat the walls as walls) and state 0-4:
- voxel arm: `d6.grain_terms_vox` at every smoothing scale and cell size of the frozen
  candidate set (voxel volume, smoothed area, wall flag);
- mesh arm (if the frozen config says `measure_mesh`): `m1.geom.grain_integrals` on
  `recon_r2.mesh_r2` (900 s mesher timeout);
- face composition: l1local voxel-face area per grain pair (`m1.measure.voxel_faces`) and the
  pair's class from the grain orientations (`PropertyModel.classify`).
Placements of frozen_config.json; a placement whose measurement fails (exception, including
the mesher timeout) is replaced by the next spare, decided before any fit. The start time is
written to runs/d6/t2_measure_start.txt and the placements used to
runs/d6/placements_used.json. Output: runs/d6/t2_p{seed}.pkl.

    uv run --group dev python -W ignore scripts/boundary_motion/d6/measure_d6.py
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

import numpy as np

from ggm.motion import d6
from ggm.motion import recon_r2 as Q
from ggm.motion.groundtruth import load_state
from ggm.motion.m1 import geom
from ggm.motion.m1.measure import measure_volumes, voxel_faces
from ggm.motion.properties import PropertyModel

HERE = Path(__file__).resolve().parent


def measure_state(vol, st, pm, cfg, seed):
    h = float(np.max(vol.spacing))
    g = d6.grain_terms_vox(vol.labels, h, sigmas=cfg["sigmas"], cells=cfg["cells"])
    rec = dict(grain_id=g["grain_id"], V=g["V"], wall=g["wall"], area=g["area"],
               w={float(s): v for s, v in g["w"].items()},
               E={int(c): v for c, v in g["E"].items()}, time=float(st.time))
    base = int(vol.labels.max()) + 1
    codes, _, wts = voxel_faces(vol, base)
    u, inv = np.unique(codes, return_inverse=True)
    area = np.bincount(inv.ravel(), wts, len(u))
    pair = np.stack([u // base, u % base], 1)
    lut = {int(a): q for a, q in zip(st.grains.grain_id, st.grains.quat)}
    ok = np.array([int(a) in lut and int(b) in lut for a, b in pair], bool)
    cls = np.full(len(pair), -1, np.int64)
    if ok.any():
        q1 = np.array([lut[int(a)] for a in pair[ok, 0]])
        q2 = np.array([lut[int(b)] for b in pair[ok, 1]])
        cls[ok] = pm.classify(q1, q2)
    rec.update(face_pair=pair, face_area=area, face_cls=cls)
    if cfg["measure_mesh"]:
        gi = geom.grain_integrals(Q.mesh_r2(vol, seed=seed))
        rec["mL"] = np.array([gi[int(i)]["curv"] + gi[int(i)]["tl_turn"] if int(i) in gi
                              else np.nan for i in g["grain_id"]])
        rec["mE"] = np.array([gi[int(i)]["E"] if int(i) in gi else np.nan
                              for i in g["grain_id"]])
        rec["m_open"] = np.array([gi[int(i)]["open_edges"] if int(i) in gi else -1
                                  for i in g["grain_id"]])
    return rec


def task(args):
    t2, seed, cfg, out = args
    t0 = time.perf_counter()
    try:
        states = [load_state(Path(t2) / f"t2_aniso_s{k}") for k in cfg["t2_states"]]
        pm = PropertyModel.from_dict(states[0].property_model)
        h = cfg["h_um"] * 1e-3
        vols = measure_volumes(states, seed, h)
        recs = [measure_state(v, st, pm, cfg, seed * 100 + k)
                for k, (v, st) in enumerate(zip(vols, states))]
        with open(Path(out) / f"t2_p{seed}.pkl", "wb") as fh:
            pickle.dump(dict(seed=seed, h=h, states=recs), fh)
        return seed, time.perf_counter() - t0, None
    except Exception:                      # noqa: BLE001 (any failure triggers a spare)
        return seed, time.perf_counter() - t0, traceback.format_exc(limit=3)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--t2", default="runs/t2/aniso")
    ap.add_argument("--out", default="runs/d6")
    ap.add_argument("--config", default=str(HERE / "frozen_config.json"))
    args = ap.parse_args()
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    cfg = json.loads(Path(args.config).read_text())
    mcfg = dict(sigmas=cfg["voxel"]["sigmas"], cells=cfg["voxel"]["cells"],
                measure_mesh=cfg["measure_mesh"], t2_states=cfg["t2_states"],
                h_um=cfg["h_um"])
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    start = datetime.datetime.now().astimezone().strftime("%Y-%m-%d %H:%M:%S %z")
    (out / "t2_measure_start.txt").write_text(start + "\n")
    print("start", start, flush=True)
    want = list(cfg["t2_placements"])
    spares = list(cfg["t2_spares"])
    used, failed = [], {}
    pending = list(want)
    with Pool(3) as pool:
        while pending:
            jobs = [(args.t2, s, mcfg, args.out) for s in pending]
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
    order = want + list(cfg["t2_spares"])
    used = sorted(used, key=order.index)
    (out / "placements_used.json").write_text(json.dumps(dict(
        start=start, used=used, failed=failed,
        end=datetime.datetime.now().astimezone().strftime("%Y-%m-%d %H:%M:%S %z")),
        indent=1) + "\n")
    print("used", used, "failed", failed)


if __name__ == "__main__":
    main()
