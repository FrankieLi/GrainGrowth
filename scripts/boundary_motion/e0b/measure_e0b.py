"""E0b measurement: E0's measurement (scripts/boundary_motion/e0/measure_e0.py, ggm.motion.e0)
unchanged, on T3a A2 or the real data, writing under runs/e0b/<dataset>.

    uv run --group dev python -W ignore scripts/boundary_motion/e0b/measure_e0b.py --dataset A2
    uv run --group dev python -W ignore scripts/boundary_motion/e0b/measure_e0b.py --dataset real

Refuses to run unless the step-0 files are committed and unchanged and runs/e0b/start.txt
exists. For `real` it also needs runs/e0b/step1.json with both maps passed, and writes
runs/e0b/real_start.txt (never overwritten) before the data file is opened.
"""
from __future__ import annotations

import argparse
import datetime
import json
import os
import pickle
import resource
import subprocess
import sys
import time
import traceback
from multiprocessing import Pool
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
OUT = ROOT / "runs" / "e0b"
sys.path.insert(0, str(ROOT / "scripts" / "boundary_motion" / "e0"))
import measure_e0 as M0  # noqa: E402

VERSIONS = M0.VERSIONS
STEP0 = [HERE / "frozen_config.json", HERE / "grade_e0b.py", HERE / "analyse_e0b.py",
         Path(__file__).resolve(), ROOT / "python/ggm/motion/e0b.py",
         ROOT / "python/ggm/motion/e0.py", ROOT / "scripts/boundary_motion/e0/measure_e0.py",
         ROOT / "scripts/boundary_motion/e0/frozen_config.json"]


def config() -> dict:
    cfg = json.loads((HERE / "frozen_config.json").read_text())
    e0 = json.loads((ROOT / "scripts/boundary_motion/e0/frozen_config.json").read_text())
    merged = dict(e0)
    merged["datasets"] = cfg["datasets"]
    merged["pool"], merged["mesher_timeout_s"] = cfg["pool"], cfg["mesher_timeout_s"]
    return merged


def state_task(args):
    cfg, ds, k = args
    from ggm.motion import e0
    from ggm.motion.m1 import geom
    from ggm.motion.t3 import t3b as T
    t0 = time.perf_counter()
    d = OUT / ds
    T.set_mesher_timeout(cfg["mesher_timeout_s"], d / f"mesher_s{k}.jsonl")
    try:
        vols, reps = M0.volumes(cfg, ds, k)
        rec = dict(dataset=ds, k=k, prep=reps, versions={})
        sms = {}
        for ver in VERSIONS:
            m = e0.measure_volume(vols[ver])
            sms[ver] = m.pop("sm")
            m["ext"] = sorted(T.exterior_grains(vols[ver].labels))
            m["origin"] = np.asarray(vols[ver].origin).tolist()
            rec["versions"][ver] = m
            with open(d / f"sm_{ver}_s{k}.pkl", "wb") as fh:
                pickle.dump(sms[ver], fh)
        h = float(cfg["h_um"]) * 1e-3
        for name, B in (("modelled", sms["odd"]),
                        ("offset_ignored", e0.translate_mesh(sms["odd"], (-h, 0.0, 0.0)))):
            pr, dd, rej, npa, npb = geom.piece_ray(sms["even"], B)
            rec[f"null_{name}"] = dict(pair=pr, d=dd, rej=rej, npa=npa, npb=npb)
        rec["peak_gb_self"] = M0.rss_gb(resource.RUSAGE_SELF)
        rec["peak_gb_mesher"] = M0.rss_gb(resource.RUSAGE_CHILDREN)
        rec["wall_s"] = time.perf_counter() - t0
        with open(d / f"s{k}.pkl", "wb") as fh:
            pickle.dump(rec, fh)
        return ("state", ds, k, None, rec["wall_s"], rec["peak_gb_self"], rec["peak_gb_mesher"])
    except Exception:                                   # noqa: BLE001
        return ("state", ds, k, traceback.format_exc(limit=6), time.perf_counter() - t0,
                M0.rss_gb(resource.RUSAGE_SELF), M0.rss_gb(resource.RUSAGE_CHILDREN))


def interval_task(args):
    cfg, ds, k, ver = args
    from ggm.motion.m1 import geom
    t0 = time.perf_counter()
    d = OUT / ds
    try:
        with open(d / f"sm_{ver}_s{k - 1}.pkl", "rb") as fh:
            A = pickle.load(fh)
        with open(d / f"sm_{ver}_s{k}.pkl", "rb") as fh:
            B = pickle.load(fh)
        pr, dd, rej, npa, npb = geom.piece_ray(A, B)
        with open(d / f"iv_{ver}_k{k}.pkl", "wb") as fh:
            pickle.dump(dict(k=k, version=ver, pair=pr, d=dd, rej=rej, npa=npa, npb=npb), fh)
        return ("interval", ds, (k, ver), None, time.perf_counter() - t0,
                M0.rss_gb(resource.RUSAGE_SELF), 0.0)
    except Exception:                                   # noqa: BLE001
        return ("interval", ds, (k, ver), traceback.format_exc(limit=6),
                time.perf_counter() - t0, M0.rss_gb(resource.RUSAGE_SELF), 0.0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=("A2", "real"))
    ap.add_argument("--pool", type=int)
    args = ap.parse_args()
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    if not M0.committed(STEP0):
        sys.exit("step-0 files not committed or changed: refusing to measure")
    if not (OUT / "start.txt").exists():
        sys.exit("runs/e0b/start.txt missing: step 0 not closed")
    cfg = config()
    ds = args.dataset
    if ds == "real":
        s1 = OUT / "step1.json"
        if not s1.exists() or not json.loads(s1.read_text()).get("maps_pass"):
            sys.exit("step 1 maps did not pass on A2 (runs/e0b/step1.json): no real read")
        rs = OUT / "real_start.txt"
        if not rs.exists():
            head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True,
                                  text=True, check=True).stdout.strip()
            rs.write_text(f"{M0.now()} first real-data read (data/anneal0_4um.npz); "
                          f"HEAD {head}\n")
        states, ivs = [0], []
    else:
        states = list(cfg["sim_states"])
        ivs = [k for k in cfg["sim_intervals"] if k in states and k - 1 in states]
    (OUT / ds).mkdir(parents=True, exist_ok=True)
    start = M0.now()
    print("start", ds, start, flush=True)
    log = dict(start=start, states={}, intervals={}, failed={})
    with Pool(args.pool or cfg["pool"], maxtasksperchild=1) as pool:
        for kind, d_, key, err, wall, pk, pm in pool.imap_unordered(
                state_task, [(cfg, ds, k) for k in states]):
            log["states"][str(key)] = dict(wall_s=wall, peak_gb_self=pk, peak_gb_mesher=pm)
            print(kind, key, f"{wall:.0f} s peak {pk:.2f} GB mesher {pm:.2f} GB",
                  "FAILED\n" + err if err else "", flush=True)
            if err:
                log["failed"][f"s{key}"] = err
        jobs = [(cfg, ds, k, v) for k in ivs for v in VERSIONS
                if f"s{k}" not in log["failed"] and f"s{k - 1}" not in log["failed"]]
        for kind, d_, key, err, wall, pk, pm in pool.imap_unordered(interval_task, jobs):
            log["intervals"][f"{key[0]}_{key[1]}"] = dict(wall_s=wall, peak_gb_self=pk)
            print(kind, key, f"{wall:.0f} s", "FAILED\n" + err if err else "", flush=True)
            if err:
                log["failed"][f"iv{key}"] = err
    log["end"] = M0.now()
    (OUT / ds / "measure_log.json").write_text(json.dumps(log, indent=1, default=float) + "\n")
    print("end", log["end"], "failed", list(log["failed"]), flush=True)


if __name__ == "__main__":
    main()
