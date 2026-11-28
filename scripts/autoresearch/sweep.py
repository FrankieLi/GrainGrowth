"""Run mesher arms on one input and score them. Reusable by every step.

  uv run python scripts/autoresearch/sweep.py --inputs runs/in/bedA_even --out runs/mr1/p1 \
      --arms scripts/autoresearch/mr1/arms_p1.json [--jobs 4]
arms file: {"name": {"input": optional other input prefix, "args": [...mesher options]}}
An arm's "input" (defaults to --inputs) lets label-field arms use their own .inr; the
evaluation always uses that input's .json/.labelmap.npy. Writes <out>/summary.csv.
"""
import argparse
import csv
import json
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
KEYS = ["arm", "bba", "bba_copy_below", "acc_all", "bdist_sym_mean_um", "bdist_ref_to_mesh_p95_um",
        "grains_missing_seen", "adjacency_jaccard", "grains_split", "staircase_index", "n_cells",
        "frac_dihedral_below_5", "seconds_total"]


def run_arm(name, spec, default_inp, outdir):
    inp = spec.get("input", default_inp)
    out = f"{outdir}/{name}/mesh"
    r = subprocess.run(["timeout", "1200", "./build/mesher/xdm_mesh", "--input", f"{inp}.inr",
                        "--out", out, "--no-medit", "--no-binary", *spec.get("args", [])],
                       cwd=ROOT, capture_output=True, text=True)
    if r.returncode != 0:
        return {"arm": name, "error": (r.stderr or r.stdout)[-300:]}
    subprocess.run(["uv", "run", "python", "scripts/evaluate.py", inp, out], cwd=ROOT,
                   check=True, capture_output=True)
    d = json.loads(Path(ROOT, out + ".fidelity.json").read_text())
    d["arm"] = name
    return d


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--inputs", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--arms", required=True)
    ap.add_argument("--jobs", type=int, default=4)
    a = ap.parse_args()
    arms = json.loads(Path(a.arms).read_text())
    with ThreadPoolExecutor(a.jobs) as ex:
        rows = list(ex.map(lambda kv: run_arm(kv[0], kv[1], a.inputs, a.out), arms.items()))
    Path(ROOT, a.out).mkdir(parents=True, exist_ok=True)
    with open(Path(ROOT, a.out, "summary.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, KEYS + ["error"], extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    for r in rows:
        if "error" in r:
            print(r["arm"], "ERROR", r["error"][-120:])
        else:
            print(r["arm"], " ".join(f"{k}={r.get(k):.4g}" if isinstance(r.get(k), float) else f"{k}={r.get(k)}"
                                     for k in KEYS[1:]))


if __name__ == "__main__":
    main()
