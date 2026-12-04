"""T3b: run the frozen analyses on the T3a measurements (no design number is set here).

`m1c`: for a window of frozen_config.json (main: states 1-5, intervals 2-5; start: states 0-1,
interval 1) the per-placement measurements of measure_t3b.py are cut to the window and
re-indexed (state k of the window = list position), written with a placements_used.json and a
copy of the frozen M1c config whose only changes are the state list and the placement ids, and
`scripts/boundary_motion/m1c/analyse_m1c.py` is run unchanged on them. Its state loader is
pointed at the T3a states (`ggm.motion.t3.t3b.load_t3_state`; C classed with A's labels).
Outputs: runs/t3b/<tag>/results/t3b_<tag>_<window>_m1c_*.

`d6`: the frozen D6 truth operator on the states' 2 um fine labels (non-periodic; grains
touching label 0 are wall grains), then `analyse_d6.build_rows` (unchanged) on the window, the
frozen clause (b) statistics and the error over assigned mobility. Outputs:
runs/t3b/<tag>/results/t3b_<tag>_<window>_d6_*.

    uv run --group dev python -W ignore scripts/boundary_motion/t3b/analyse_t3b.py m1c --tag A
    uv run --group dev python -W ignore scripts/boundary_motion/t3b/analyse_t3b.py d6 --tag A
"""
from __future__ import annotations

import argparse
import json
import os
import pickle
import re
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(HERE.parent / "m1c"))
sys.path.insert(0, str(HERE.parent / "d6"))

from ggm.motion import d6  # noqa: E402
from ggm.motion.t3 import t3b as T  # noqa: E402

CFG_PATH = HERE / "frozen_config.json"


def load_cfg(path=CFG_PATH):
    return json.loads(Path(path).read_text())


def view(m: dict, states: list, intervals: list) -> dict:
    """Measurement of one placement cut to `states` (indices into the measured list) and the
    intervals ending at `intervals`, re-indexed from 0 and 1."""
    pos = {k: q for q, k in enumerate(m["state_index"])}
    out = {k: v for k, v in m.items() if k not in ("states", "intervals")}
    out["states"] = []
    for n, k in enumerate(states):
        s = dict(m["states"][pos[k]])
        s["k"] = n
        out["states"].append(s)
    out["intervals"] = []
    for k in intervals:
        iv = dict(next(i for i in m["intervals"] if m["state_index"][i["k"]] == k))
        iv["k"] = states.index(k)
        assert states[iv["k"] - 1] == k - 1
        out["intervals"].append(iv)
    return out


# ---------------------------------------------------------------------- M1c
def cmd_m1c(args):
    cfg = load_cfg(args.config)
    tag, wname = args.tag, args.window
    win = cfg["windows"][wname]
    run = args.runs / tag
    used = json.loads((run / "m1c_placements_used.json").read_text())
    places = used["used"][:len(cfg["placements_main"])]
    vdir = run / f"m1c_{wname}"
    vdir.mkdir(parents=True, exist_ok=True)
    for p in places:
        with open(run / f"m1c_p{p}.pkl", "rb") as fh:
            m = pickle.load(fh)
        with open(vdir / f"t2_p{p}.pkl", "wb") as fh:
            pickle.dump(view(m, win["states"], win["intervals"]), fh)
    (vdir / "placements_used.json").write_text(json.dumps(dict(used, used=places)) + "\n")
    mc = json.loads((ROOT / cfg["m1c_config"]).read_text())
    mc.update(t2_states=list(win["states"]), t2_placements=places,
              t2_spares=[], t3b_note="frozen M1c config; t2_states, t2_placements, t2_spares "
              "set by analyse_t3b.py for a T3a window")
    (vdir / "m1c_config.json").write_text(json.dumps(mc, indent=1) + "\n")
    res = run / "results"
    res.mkdir(parents=True, exist_ok=True)

    import analyse_m1c as AM
    model = json.loads((ROOT / cfg["class_model"]).read_text())
    sdir = args.states_dir or ROOT / cfg["states_dir"][tag]
    prefix = cfg["state_prefix"][tag]

    def load_state(path):
        k = int(re.fullmatch(r"t2_aniso_s(\d+)", Path(path).name).group(1))
        return T.load_t3_state(T.state_path(sdir, prefix, k), model=model)
    AM.load_state = load_state
    sys.argv = ["analyse_m1c.py", "--t2", str(sdir), "--meas", str(vdir), "--config",
                str(vdir / "m1c_config.json"), "--results", str(res), "--prefix",
                f"t3b_{tag}_{wname}_m1c"]
    t0 = time.time()
    AM.main()
    print(f"m1c {tag} {wname}: {time.time() - t0:.0f} s", flush=True)


# ---------------------------------------------------------------------- D6
def truth_task(a):
    path, d6c, model = a
    t0 = time.perf_counter()
    st = T.load_t3_state(path, model=model)
    h = float(np.asarray(st.fine.spacing)[0])
    to = d6c["truth_operator"]
    cell = int(to["E"]["candidate"][1:])
    lab = st.fine.labels
    g = d6.grain_terms_vox(lab, h, sigmas=d6c["voxel"]["sigmas"], cells=[cell], periodic=False)
    ext = T.exterior_grains(lab)
    L = np.array([d6.L_candidates({s: g["w"][s][q] for s in g["w"]})[to["L"]["candidate"]]
                  for q in range(len(g["grain_id"]))])
    vol = dict(zip(st.grains.grain_id.tolist(), st.grains.volume.tolist()))
    rate = dict(zip(st.grains.grain_id.tolist(), st.grains.volume_rate.tolist()))
    f = st.faces
    mg = f.M * f.gamma
    comp, amix, atot = {}, {}, {}
    for (a_, b_), A, c, m in zip(f.pair, f.area, f.cls, mg):
        for gg in (int(a_), int(b_)):
            comp.setdefault(gg, np.zeros(3))
            if 0 <= c < 3:
                comp[gg][c] += A
            amix[gg] = amix.get(gg, 0.0) + A * m
            atot[gg] = atot.get(gg, 0.0) + A
    gid = g["grain_id"]
    return dict(state=st.state_id, time=float(st.time), grain_id=gid, two_pi_L=L,
                E=g["E"][cell], V=np.array([vol.get(int(i), np.nan) for i in gid]),
                V_count=g["V"], rate=np.array([rate.get(int(i), np.nan) for i in gid]),
                area=g["area"], comp=np.array([comp.get(int(i), np.zeros(3)) for i in gid]),
                mg_assigned=np.array([amix.get(int(i), np.nan) / atot.get(int(i), np.nan)
                                      for i in gid]),
                wall_grain=np.array([int(i) in ext for i in gid]),
                events=[e for e in st.events if e.get("type") == "grain_vanish"],
                wall=time.perf_counter() - t0)


def cmd_d6(args):
    import analyse_d6 as AD
    cfg = load_cfg(args.config)
    tag = args.tag
    d6c = json.loads((ROOT / cfg["d6_config"]).read_text())
    model = json.loads((ROOT / cfg["class_model"]).read_text())
    run = args.runs / tag
    sdir = args.states_dir or ROOT / cfg["states_dir"][tag]
    prefix = cfg["state_prefix"][tag]
    ks = cfg.get("states_measured_by_tag", {}).get(tag, cfg["states_measured"])
    tp = run / "d6_truth.pkl"
    if tp.exists():
        truth = pickle.loads(tp.read_bytes())
    else:
        with Pool(args.pool, maxtasksperchild=1) as pool:
            truth = pool.map(truth_task, [(T.state_path(sdir, prefix, k), d6c, model)
                                          for k in ks], chunksize=1)
        tp.write_bytes(pickle.dumps(truth))
    for t in truth:          # wall grains (touching label 0) out of the truth tables
        t["V"] = np.where(t["wall_grain"], np.nan, t["V"])
    used = json.loads((run / "d6_placements_used.json").read_text())
    places = used["used"][:len(cfg["placements_main"])]
    meas = [pickle.loads((run / f"d6_p{p}.pkl").read_bytes()) for p in places]
    res = run / "results"
    res.mkdir(parents=True, exist_ok=True)
    h = cfg["h_um"] * 1e-3
    summ = dict(tag=tag, placements=places, truth_s=[t["wall"] for t in truth])
    for wname, win in cfg["windows"].items():
        if not all(k in ks for k in win["states"]):
            continue
        pos = [ks.index(k) for k in win["states"]]
        mv = [dict(m, states=[m["states"][q] for q in pos]) for m in meas]
        tv = [truth[q] for q in pos]
        rows, vanish = AD.build_rows(mv, tv, d6c, h)
        ok = [r for r in rows if r["D_ok"]]
        st = AD.clause_b_stats(ok)
        if tag == "C":
            for r in rows:
                r["mg_assigned"] = 1.0
        ea = np.array([(r["k_est"] - r["k_true"]) / r["mg_assigned"] for r in ok])
        ea = ea[np.isfinite(ea)]
        B = AD.boot(ok, lambda rr: np.median([(r["k_est"] - r["k_true"]) / r["mg_assigned"]
                                              for r in rr]) if rr else np.nan,
                    d6c["bootstrap"]["draws"], d6c["bootstrap"]["seed"]) if ok else []
        Bm = AD.boot(ok, lambda rr: AD.clause_b_stats(rr)["median"],
                     d6c["bootstrap"]["draws"], d6c["bootstrap"]["seed"]) if ok else []
        summ[wname] = dict(rows=len(rows), rows_D_ok=len(ok),
                           grains_D_ok=len({r["grain"] for r in ok}),
                           rel_median=st["median"], rel_rms=st["rms"],
                           rel_within15=st.get("within15"),
                           rel_median_ci=np.nanpercentile(Bm, [2.5, 97.5]).tolist()
                           if len(Bm) else None,
                           over_assigned_median=float(np.median(ea)) if len(ea) else np.nan,
                           over_assigned_rms=float(np.sqrt(np.mean(ea ** 2))) if len(ea)
                           else np.nan,
                           over_assigned_median_ci=np.nanpercentile(B, [2.5, 97.5]).tolist()
                           if len(B) else None,
                           truth_k_le_0=int(sum(r["k_true"] <= 0 for r in ok)))
        AD.write_csv(res / f"t3b_{tag}_{wname}_d6_grains.csv", rows)
        print(tag, wname, json.dumps(summ[wname], default=float), flush=True)
    (res / f"t3b_{tag}_d6_summary.json").write_text(json.dumps(summ, indent=1, default=float)
                                                   + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("m1c", "d6"))
    ap.add_argument("--tag", required=True)
    ap.add_argument("--window", default="main")
    ap.add_argument("--config", type=Path, default=CFG_PATH)
    ap.add_argument("--runs", type=Path, default=ROOT / "runs" / "t3b")
    ap.add_argument("--states-dir", type=Path)
    ap.add_argument("--pool", type=int, default=2)
    args = ap.parse_args()
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    {"m1c": cmd_m1c, "d6": cmd_d6}[args.cmd](args)


if __name__ == "__main__":
    main()
