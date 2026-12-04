"""E0b grader (criteria e1-e4 of scripts/boundary_motion/e0b/frozen_config.json).

Reads runs/e0b/{start.txt, t3a_A2/run_start.txt, A2/measure_log.json, step1.json,
real_start.txt, step2.json}; writes docs/boundary_motion/results/e0b_grades.json.

    uv run --group dev python scripts/boundary_motion/e0b/grade_e0b.py
"""
from __future__ import annotations

import datetime
import json
import subprocess
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
OUT = ROOT / "runs" / "e0b"
RES = ROOT / "docs" / "boundary_motion" / "results"
CFG = json.loads((HERE / "frozen_config.json").read_text())
STEP0 = [HERE / "frozen_config.json", HERE / "grade_e0b.py", HERE / "analyse_e0b.py",
         HERE / "measure_e0b.py", ROOT / "python/ggm/motion/e0b.py"]
FMT = "%Y-%m-%d %H:%M:%S %z"


def git_times(path: Path):
    r = subprocess.run(["git", "log", "--format=%cI", "--", str(path)], cwd=ROOT,
                       capture_output=True, text=True, check=True).stdout.split()
    t = [datetime.datetime.fromisoformat(x) for x in r]
    return (min(t), max(t)) if t else (None, None)


def stamp(path: Path):
    if not path.exists():
        return None
    return datetime.datetime.strptime(" ".join(path.read_text().split()[:3]), FMT)


def main():
    g = {}
    t_start = stamp(OUT / "start.txt")
    t_run = stamp(OUT / "t3a_A2" / "run_start.txt")
    ml = OUT / "A2" / "measure_log.json"
    t_meas = (datetime.datetime.strptime(json.loads(ml.read_text())["start"], FMT)
              if ml.exists() else None)
    t_real = stamp(OUT / "real_start.txt")
    times = {str(p.relative_to(ROOT)): git_times(p) for p in STEP0}
    first = [t[0] for t in times.values()]
    last = [t[1] for t in times.values()]
    seq = [t for t in (t_start, t_run, t_meas, t_real) if t is not None]
    ok = (t_start is not None and all(t is not None and t < t_start for t in first)
          and all(a <= b for a, b in zip(seq, seq[1:])))
    g["e1"] = dict(start=str(t_start), a2_run_start=str(t_run), a2_measure_start=str(t_meas),
                   real_start=str(t_real),
                   committed={k: [str(v[0]), str(v[1])] for k, v in times.items()},
                   edited_after_start=[bool(t_start and t and t > t_start) for t in last],
                   pass_=bool(ok))
    s1p = OUT / "step1.json"
    if s1p.exists():
        s1 = json.loads(s1p.read_text())
        keep = ("bin", "cls", "judged", "powered", "ratio", "ratio_ci", "upper", "inside")
        g["e2"] = dict(pass_=bool(s1["maps_pass"]), verdict=s1["verdict"],
                       curvature=[{k: r.get(k) for k in keep if k in r}
                                  for r in s1["curvature"]],
                       per_class=[{k: r.get(k) for k in keep if k in r}
                                  for r in s1["per_class"]],
                       displacement=[{k: r.get(k) for k in keep if k in r}
                                     for r in s1["displacement"]],
                       twin=[{k: r.get(k) for k in ("bin", "M_twin_A", "M_twin_A2", "E_A",
                                                     "E_A2", "u", "u_used")}
                             for r in s1["twin"]],
                       rule=CFG["criteria"]["e2"]["rule"])
    else:
        g["e2"] = dict(pass_=False, note="step 1 not run")
    s2p = OUT / "step2.json"
    if not s2p.exists():
        g["e3"] = g["e4"] = dict(pass_=False, note="step 2 not run (stop rule or pending)")
    else:
        s2 = json.loads(s2p.read_text())
        bb = s2["bias_bar"]
        per = [dict(bin=r["bin"], F2=r["F2"], F2_ci=r["F2_ci"],
                    Q_full_real_pred=r.get("Q_full_real_pred")) for r in s2["curvature"]]
        stated = all(r["F2"] == r["F2"] for r in per if r["bin"] != "<16") and \
            bb["F_widening"] == bb["F_widening"]
        g["e3"] = dict(pass_=bool(stated and bb["delta"] == bb["delta"]), per_size_bin=per,
                       displacement=[dict(bin=r["bin"], F2_y=r["F2_y"], F2_y_ci=r["F2_y_ci"],
                                          sd_full_y_real_pred_um=r["sd_full_y_real_pred_um"])
                                     for r in s2["displacement"]],
                       F_widening=bb["F_widening"], delta=bb["delta"], delta_ci=bb["delta_ci"],
                       delta_cm=bb["delta_cm"], widened_bar_pct=bb["widened_bar_pct"],
                       W=bb["W"])
        g["e4"] = dict(pass_=bool(s2["outlier_rule"]["proposal"] and s2["tiers"]["nearer"]),
                       outlier_rule={k: v for k, v in s2["outlier_rule"].items()},
                       tier=s2["tiers"]["nearer"], L1=s2["tiers"]["L1"])
    g["all_pass"] = all(g[k]["pass_"] for k in ("e1", "e2", "e3", "e4"))
    (RES / "e0b_grades.json").write_text(json.dumps(g, indent=1, default=float) + "\n")
    print(json.dumps({k: (v["pass_"] if isinstance(v, dict) else v) for k, v in g.items()},
                     indent=1))


if __name__ == "__main__":
    main()
