"""MR0: baselines of the ported mesher on test bed A (held-out layers). Writes runs/mr0/summary.csv."""
import csv
import json
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
INP = "runs/in/A_even"
ARMS = {
    "default": [],
    "no_features": ["--features", "none"],
    "weights_s6": ["--weights", f"{INP}_s6.weights.inr"],
    "centroid_init": ["--init", "centroid"],
    "topology2": ["--facet-topology", "2"],
    "fine_dist": ["--facet-distance", "0.001"],
    "perturb_exude": ["--perturb", "30", "--exude", "30"],
}


def run(arm):
    out = f"runs/mr0/{arm}/A_even"
    subprocess.run(["./build/mesher/xdm_mesh", "--input", f"{INP}.inr", "--out", out, "--no-medit",
                    "--no-binary", *ARMS[arm]], cwd=ROOT, check=True, capture_output=True)
    r = subprocess.run(["uv", "run", "python", "scripts/evaluate.py", INP, out], cwd=ROOT,
                       check=True, capture_output=True, text=True)
    d = json.loads(Path(ROOT, out + ".fidelity.json").read_text())
    d["arm"] = arm
    return d


if __name__ == "__main__":
    if not Path(ROOT, f"{INP}_s6.weights.inr").exists():
        subprocess.run(["uv", "run", "python", "-c",
                        "import numpy as np;from ggm.inr import *;from ggm.weights import label_weights;"
                        f"a,sp,o=read_inr('{INP}.inr');write_inr('{INP}_s6.weights.inr',label_weights(a,sp,0.006),sp,o)"],
                       cwd=ROOT, check=True)
    with ThreadPoolExecutor(4) as ex:
        rows = list(ex.map(run, ARMS))
    keys = ["arm", "bba", "bba_copy_below", "acc_all", "bdist_sym_mean_um", "bdist_ref_to_mesh_p95_um",
            "grains_missing_seen", "adjacency_jaccard", "grains_split", "staircase_index", "n_cells",
            "frac_dihedral_below_5", "min_dihedral_deg", "seconds_total"]
    Path(ROOT, "runs/mr0").mkdir(parents=True, exist_ok=True)
    with open(ROOT / "runs/mr0/summary.csv", "w", newline="") as f:
        w = csv.DictWriter(f, keys, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    for r in rows:
        print(r["arm"], *(f"{r.get(k):.4g}" if isinstance(r.get(k), float) else r.get(k) for k in keys[1:]))
