"""E0 grader (criteria e1-e4 of scripts/boundary_motion/e0/frozen_config.json).

Reads runs/e0/step1.json, runs/e0/step2.json (absent when the stop rule fired) and
runs/e0/real_start.txt; writes docs/boundary_motion/results/e0_grades.json.

    uv run --group dev python scripts/boundary_motion/e0/grade_e0.py
"""
from __future__ import annotations

import datetime
import json
import subprocess
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
OUT = ROOT / "runs" / "e0"
RES = ROOT / "docs" / "boundary_motion" / "results"
CFG = json.loads((HERE / "frozen_config.json").read_text())


def first_commit_time(path: Path):
    r = subprocess.run(["git", "log", "--diff-filter=A", "--format=%cI", "--", str(path)],
                       cwd=ROOT, capture_output=True, text=True, check=True).stdout.split()
    return datetime.datetime.fromisoformat(r[-1]) if r else None


def last_commit_time(path: Path):
    r = subprocess.run(["git", "log", "-1", "--format=%cI", "--", str(path)], cwd=ROOT,
                       capture_output=True, text=True, check=True).stdout.strip()
    return datetime.datetime.fromisoformat(r) if r else None


def main():
    g = {}
    # e1
    rs = OUT / "real_start.txt"
    files = [HERE / "frozen_config.json", HERE / "grade_e0.py"]
    t_first = [first_commit_time(p) for p in files]
    t_last = [last_commit_time(p) for p in files]
    if rs.exists():
        txt = rs.read_text().strip()
        t_real = datetime.datetime.strptime(" ".join(txt.split()[:3]), "%Y-%m-%d %H:%M:%S %z")
        ok = all(t is not None and t < t_real for t in t_first)
        g["e1"] = dict(real_start=str(t_real), committed=[str(t) for t in t_first],
                       last_commit=[str(t) for t in t_last],
                       edited_after_start=[bool(t and t > t_real) for t in t_last], pass_=ok)
    else:
        g["e1"] = dict(real_start=None, committed=[str(t) for t in t_first],
                       pass_=all(t is not None for t in t_first),
                       note="no real-data read (stop rule or not yet run)")
    # e2
    s1 = json.loads((OUT / "step1.json").read_text())
    g["e2"] = dict(pass_=bool(s1["map_established"]),
                   by_quantity={q: dict(established=v["established"],
                                        judged_row_share=v["judged_row_share"],
                                        bins=[dict(bin=r["bin"], judged=r["judged"],
                                                   pred_over_obs_sd=r["pred_over_obs_sd"],
                                                   inside=r["inside"], M_A=r["M_A"],
                                                   M_A_ci=r["M_A_ci"]) for r in v["bins"]])
                                for q, v in s1["prediction_B"].items()},
                   rule=CFG["criteria"]["e2"]["rule"])
    s2p = OUT / "step2.json"
    if not s2p.exists():
        g["e3"] = g["e4"] = dict(pass_=False, note="step 2 not run (stop rule)")
    else:
        s2 = json.loads(s2p.read_text())
        bb = s2["bias_bar"]
        per_bin = [dict(bin=r["bin"], F2=r["F2"], F2_ci=r["F2_ci"], F2_y=r["F2_y"],
                        F2_y_ci=r["F2_y_ci"], Q_full_real_pred=r["Q_full_real_pred"],
                        map_bin=r["map_bin"]) for r in s2["prediction_real"]]
        stated = all(r["F2"] is not None and r["F2_ci"][0] is not None for r in per_bin)
        g["e3"] = dict(pass_=bool(stated and bb["delta"] == bb["delta"]),
                       per_size_bin=per_bin, F_widening=bb["F_widening"], delta=bb["delta"],
                       delta_ci=bb["delta_ci"], widened_bar_pct=bb["widened_bar_pct"],
                       W=bb["W"], check_A=bb["check_A"])
        g["e4"] = dict(pass_=bool(s2["outlier_rule"]["proposal"] and s2["tiers"]["nearer"]),
                       outlier_rule=s2["outlier_rule"], tier=s2["tiers"]["nearer"],
                       L1=s2["tiers"]["L1"])
    g["all_pass"] = all(g[k]["pass_"] for k in ("e1", "e2", "e3", "e4"))
    (RES / "e0_grades.json").write_text(json.dumps(g, indent=1, default=float) + "\n")
    print(json.dumps({k: (v["pass_"] if isinstance(v, dict) else v) for k, v in g.items()},
                     indent=1))


if __name__ == "__main__":
    main()
