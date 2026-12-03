"""T3b: measure T3a states with the frozen M1c (and D6) measurement code.

Per placement of scripts/boundary_motion/t3b/frozen_config.json (a fine-voxel parity of the
measured 4 um grid, `ggm.motion.t3.t3b.placement_volume`): the M1c arms
(`m1.indicators.measure_sequence`, unchanged) on every state of the run (0-5), or the D6
grain terms (`measure_d6.measure_state`, unchanged, plus the label-0 wall flag). The mesher
timeout is the config's `mesher_timeout_s`. A placement that fails (exception, mesher timeout)
is replaced by the next spare, decided before any fit. Per placement the wall time and the
peak memory (this process and the mesher) are recorded.

For A, B and C (not the throwaway smoke states) the script refuses to run unless the config,
the grader and this script are committed and unchanged, and it writes the measurement start time
to runs/t3b/measure_start.txt on its first run (never overwritten).

    uv run --group dev python -W ignore scripts/boundary_motion/t3b/measure_t3b.py \
        --tag A --arm m1c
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
sys.path.insert(0, str(HERE.parent / "d6"))

from ggm.motion.t3 import t3b as T  # noqa: E402

SCORED = ("A", "B", "C")


def now():
    return datetime.datetime.now().astimezone().strftime("%Y-%m-%d %H:%M:%S %z")


def rss_gb(who):
    r = resource.getrusage(who).ru_maxrss
    return r / 1e9 if sys.platform == "darwin" else r / 1e6


def model_dict(cfg):
    return json.loads((ROOT / cfg["class_model"]).read_text())


def load_states(cfg, tag, states_dir, ks):
    model = model_dict(cfg)
    return [T.load_t3_state(T.state_path(states_dir, cfg["state_prefix"].get(tag, tag), k),
                            model=model) for k in ks]


def vols_for(cfg, tag, states_dir, ks, parity):
    h = cfg["h_um"] * 1e-3
    vols = []
    for k in ks:
        st = T.load_t3_state(T.state_path(states_dir, cfg["state_prefix"].get(tag, tag), k))
        vols.append(T.placement_volume(st, parity, h))
        del st
    return vols


def task(args):
    arm, tag, states_dir, pid, cfg, out = args
    t0 = time.perf_counter()
    T.set_mesher_timeout(cfg["mesher_timeout_s"], Path(out) / f"{arm}_mesher_p{pid}.jsonl")
    try:
        pl = cfg["placements"][str(pid)]
        ks = cfg.get("states_measured_by_tag", {}).get(tag, cfg["states_measured"])
        vols = vols_for(cfg, tag, states_dir, ks, pl["parity"])
        if arm == "m1c":
            from ggm.motion.m1.indicators import measure_sequence
            m = measure_sequence(vols, pl["seed"])
            m.update(tag=tag, placement=pid, parity=pl["parity"], state_index=list(ks))
        else:
            import measure_d6 as MD
            from ggm.motion.properties import PropertyModel
            d6c = json.loads((ROOT / cfg["d6_config"]).read_text())
            mcfg = dict(sigmas=d6c["voxel"]["sigmas"], cells=d6c["voxel"]["cells"],
                        measure_mesh=d6c["measure_mesh"], h_um=d6c["h_um"])
            sts = load_states(cfg, tag, states_dir, ks)
            pm = PropertyModel.from_dict(sts[0].property_model)
            recs = []
            for k, (v, st) in enumerate(zip(vols, sts)):
                rec = MD.measure_state(v, st, pm, mcfg, pl["d6_seed"] * 100 + k)
                ext = T.exterior_grains(v.labels)
                rec["wall_outer_layer"] = rec["wall"].copy()
                rec["wall"] = np.array([bool(w) or int(g) in ext
                                        for g, w in zip(rec["grain_id"], rec["wall"])])
                recs.append(rec)
            m = dict(seed=pl["d6_seed"], h=cfg["h_um"] * 1e-3, states=recs, tag=tag,
                     placement=pid, parity=pl["parity"], state_index=list(ks))
        m["peak_gb_self"] = rss_gb(resource.RUSAGE_SELF)
        m["peak_gb_mesher"] = rss_gb(resource.RUSAGE_CHILDREN)
        m["wall_s_task"] = time.perf_counter() - t0
        with open(Path(out) / f"{arm}_p{pid}.pkl", "wb") as fh:
            pickle.dump(m, fh)
        return pid, time.perf_counter() - t0, None, m["peak_gb_self"], m["peak_gb_mesher"], \
            m.get("wall", {})
    except Exception:                      # noqa: BLE001 (any failure triggers a spare)
        return pid, time.perf_counter() - t0, traceback.format_exc(limit=5), \
            rss_gb(resource.RUSAGE_SELF), rss_gb(resource.RUSAGE_CHILDREN), {}


def committed(paths):
    r = subprocess.run(["git", "status", "--porcelain", "--", *map(str, paths)], cwd=ROOT,
                       capture_output=True, text=True, check=True)
    return r.stdout.strip() == ""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--arm", choices=("m1c", "d6"), default="m1c")
    ap.add_argument("--states-dir", type=Path)
    ap.add_argument("--out", type=Path)
    ap.add_argument("--config", type=Path, default=HERE / "frozen_config.json")
    ap.add_argument("--pool", type=int)
    ap.add_argument("--placements", type=int, nargs="*")
    ap.add_argument("--timeout", type=int, help="smoke only: override the mesher timeout")
    args = ap.parse_args()
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    cfg = json.loads(args.config.read_text())
    tag = args.tag
    states_dir = args.states_dir or ROOT / cfg["states_dir"][tag]
    out = args.out or ROOT / "runs" / "t3b" / tag
    out.mkdir(parents=True, exist_ok=True)
    if tag in SCORED:
        if args.timeout is not None or args.config != HERE / "frozen_config.json":
            sys.exit("A, B and C use the frozen config and timeout only")
        need = [args.config, HERE / "grade_t3b.py", HERE / "analyse_t3b.py", Path(__file__)]
        if not committed(need):
            sys.exit("config, grader or scripts not committed: refusing to measure A, B, C")
        ms = ROOT / "runs" / "t3b" / "measure_start.txt"
        if not ms.exists():
            head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True,
                                  text=True, check=True).stdout.strip()
            ms.write_text(f"{now()} first measurement of a scored state ({tag}, {args.arm}); "
                          f"HEAD {head}\n")
    if args.timeout is not None:
        cfg["mesher_timeout_s"] = args.timeout
    start = now()
    (out / f"{args.arm}_start.txt").write_text(start + "\n")
    print("start", start, "timeout", cfg["mesher_timeout_s"], flush=True)
    want = list(args.placements or cfg["placements_main"])
    spares = [] if args.placements else list(cfg["placements_spare"])
    used, failed, info = [], {}, {}
    pending = list(want)
    with Pool(args.pool or cfg["pool"], maxtasksperchild=1) as pool:
        while pending:
            jobs = [(args.arm, tag, str(states_dir), p, cfg, str(out)) for p in pending]
            pending = []
            for pid, wall, err, pk, pm, w in pool.imap_unordered(task, jobs):
                info[pid] = dict(wall_s=wall, peak_gb_self=pk, peak_gb_mesher=pm, stages=w)
                if err is None:
                    used.append(pid)
                    print(f"placement {pid}: {wall:.0f} s, peak {pk:.2f} GB (mesher {pm:.2f})",
                          json.dumps(w), flush=True)
                else:
                    failed[pid] = "\n".join(err.strip().splitlines()[-5:])
                    print(f"placement {pid} failed after {wall:.0f} s: {failed[pid]}",
                          flush=True)
                    if spares:
                        pending.append(spares.pop(0))
    order = want + list(cfg["placements_spare"])
    used = sorted(used, key=order.index)
    (out / f"{args.arm}_placements_used.json").write_text(json.dumps(dict(
        start=start, end=now(), used=used, failed=failed, info=info,
        mesher_timeout_s=cfg["mesher_timeout_s"]), indent=1, default=float) + "\n")
    print("used", used, "failed", list(failed))


if __name__ == "__main__":
    main()
