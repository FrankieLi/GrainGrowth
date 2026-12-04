"""E0 measurement: full volume and its even and odd halves (ggm.motion.e0), frozen M1c rim
curvature and lap-smoothed displacement mesh per volume, null displacement even -> odd per
state (z offset modelled; the offset-ignored diagnostic beside), and for simulated datasets the
piece-ray interval displacement per version.

    uv run --group dev python -W ignore scripts/boundary_motion/e0/measure_e0.py --dataset A
    uv run --group dev python -W ignore scripts/boundary_motion/e0/measure_e0.py --dataset real

For `real` the script refuses to run unless the config, the grader, the analysis and this
script are committed and unchanged, and unless step 1 passed (runs/e0/step1.json); it writes
runs/e0/real_start.txt (never overwritten) before the data file is opened.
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
OUT = ROOT / "runs" / "e0"
VERSIONS = ("full", "even", "odd")


def now():
    return datetime.datetime.now().astimezone().strftime("%Y-%m-%d %H:%M:%S %z")


def rss_gb(who):
    r = resource.getrusage(who).ru_maxrss
    return r / 1e9 if sys.platform == "darwin" else r / 1e6


def volumes(cfg, ds, k):
    """(full, even, odd) MeasuredVolumes and preparation reports."""
    from ggm.motion import e0
    from ggm.motion.vexp import MeasuredVolume
    sp_ = cfg["split"]
    if ds == "real":
        from ggm.motion.t3.start import fit_mask
        d = np.load(ROOT / cfg["datasets"]["real"]["path"])
        lab0 = d["labels"].astype(np.int32)
        sp, org = np.asarray(d["spacing"], float), np.asarray(d["origin"], float)
        conf = d["conf"].astype(np.float32)
        sm = fit_mask(lab0, sp, org)
        mask = sm.grid(lab0.shape, sp, org)
        meta = dict(state_id="anneal0", excluded_layers=list(map(int, sm.excluded)))
    else:
        v = MeasuredVolume.load(ROOT / cfg["datasets"][ds]["vexp"].format(k=k))
        lab0, sp, org, conf = v.labels.astype(np.int32), v.spacing, v.origin, v.conf
        mask = lab0 > 0
        meta = dict(state_id=f"t3a_{ds}_s{k}")
    full, rf = e0.prep_labels(lab0, mask, sp_["min_voxels_full"])
    vf = MeasuredVolume(labels=full, spacing=sp, origin=org,
                        conf=np.where(full > 0, conf, 0).astype(np.float32), meta=meta)
    ve, re_ = e0.half_volume(lab0, mask, sp, org, 0, sp_["min_voxels_half"], conf, meta)
    vo, ro = e0.half_volume(lab0, mask, sp, org, 1, sp_["min_voxels_half"], conf, meta)
    return dict(full=vf, even=ve, odd=vo), dict(full=rf, even=re_, odd=ro)


def state_task(args):
    cfg, ds, k = args
    from ggm.motion import e0
    from ggm.motion.m1 import geom
    from ggm.motion.t3 import t3b as T
    t0 = time.perf_counter()
    d = OUT / ds
    T.set_mesher_timeout(cfg["mesher_timeout_s"], d / f"mesher_s{k}.jsonl")
    try:
        vols, reps = volumes(cfg, ds, k)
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
        rec["peak_gb_self"] = rss_gb(resource.RUSAGE_SELF)
        rec["peak_gb_mesher"] = rss_gb(resource.RUSAGE_CHILDREN)
        rec["wall_s"] = time.perf_counter() - t0
        with open(d / f"s{k}.pkl", "wb") as fh:
            pickle.dump(rec, fh)
        return ("state", ds, k, None, rec["wall_s"], rec["peak_gb_self"], rec["peak_gb_mesher"])
    except Exception:                                   # noqa: BLE001
        return ("state", ds, k, traceback.format_exc(limit=6), time.perf_counter() - t0,
                rss_gb(resource.RUSAGE_SELF), rss_gb(resource.RUSAGE_CHILDREN))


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
                rss_gb(resource.RUSAGE_SELF), 0.0)
    except Exception:                                   # noqa: BLE001
        return ("interval", ds, (k, ver), traceback.format_exc(limit=6),
                time.perf_counter() - t0, rss_gb(resource.RUSAGE_SELF), 0.0)


def committed(paths):
    r = subprocess.run(["git", "status", "--porcelain", "--", *map(str, paths)], cwd=ROOT,
                       capture_output=True, text=True, check=True)
    return r.stdout.strip() == ""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=("A", "B", "real"))
    ap.add_argument("--config", type=Path, default=HERE / "frozen_config.json")
    ap.add_argument("--pool", type=int)
    ap.add_argument("--states", type=int, nargs="*")
    args = ap.parse_args()
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    cfg = json.loads(args.config.read_text())
    ds = args.dataset
    (OUT / ds).mkdir(parents=True, exist_ok=True)
    if ds == "real":
        need = [args.config, HERE / "grade_e0.py", HERE / "analyse_e0.py", Path(__file__),
                ROOT / "python/ggm/motion/e0.py"]
        if args.config != HERE / "frozen_config.json" or not committed(need):
            sys.exit("config, grader or scripts not committed: refusing to read real data")
        s1 = OUT / "step1.json"
        if not s1.exists() or not json.loads(s1.read_text()).get("map_established"):
            sys.exit("step 1 map not established (runs/e0/step1.json): stop rule, no real read")
        rs = OUT / "real_start.txt"
        if not rs.exists():
            head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True,
                                  text=True, check=True).stdout.strip()
            rs.write_text(f"{now()} first real-data read (data/anneal0_4um.npz); HEAD {head}\n")
        states, ivs = [0], []
    else:
        states = list(args.states if args.states is not None else cfg["sim_states"])
        ivs = [k for k in cfg["sim_intervals"] if k in states and k - 1 in states]
    start = now()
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
    log["end"] = now()
    (OUT / ds / "measure_log.json").write_text(json.dumps(log, indent=1, default=float) + "\n")
    print("end", log["end"], "failed", list(log["failed"]), flush=True)


if __name__ == "__main__":
    main()
