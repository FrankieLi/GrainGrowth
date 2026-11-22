"""Score a mesh against the reference volume.

  uv run python scripts/evaluate.py runs/in/crop20 runs/smoke/crop20 [--eval heldout|all]
First argument: the input prefix from make_inputs.py (reads .json and .labelmap.npy).
Second: the mesh prefix from xdm_mesh (reads .xmesh, .stats.json). Writes <mesh>.fidelity.json.
"""
import argparse
import json
import time
from pathlib import Path

from ggm.fidelity import copy_layer_baseline, evaluate, load_mesh_for_eval, save_json
from ggm.voxelize import Volume

ap = argparse.ArgumentParser()
ap.add_argument("inputs")
ap.add_argument("mesh")
ap.add_argument("--eval", default="auto", choices=["auto", "heldout", "all"])
ap.add_argument("--band", type=float, default=0.004, help="boundary band half-width, mm")
a = ap.parse_args()

t = time.time()
meta = json.loads(Path(a.inputs + ".json").read_text())
ref = Volume.load(meta["volume"])
mesh = load_mesh_for_eval(a.mesh + ".xmesh", a.inputs + ".labelmap.npy")
mode = a.eval
if mode == "auto":
    mode = "heldout" if meta["layers_heldout"] else "all"
layers = meta["layers_heldout"] if mode == "heldout" else meta["layers_seen"]
res = evaluate(mesh, ref, crop=meta["crop"], eval_layers=layers, band=a.band,
               seen_layers=meta["layers_seen"])
if mode == "heldout":
    res.update(copy_layer_baseline(ref, meta["crop"], layers, band=a.band))
res["eval_mode"] = mode
stats = Path(a.mesh + ".stats.json")
if stats.exists():
    s = json.loads(stats.read_text())
    for k in ("n_cells", "n_vertices", "min_dihedral_deg", "n_dihedral_below_5", "seconds_total"):
        res[k] = s[k]
    res["frac_dihedral_below_5"] = s["n_dihedral_below_5"] / max(s["n_cells"], 1)
res["seconds_eval"] = time.time() - t
save_json(res, a.mesh + ".fidelity.json")
keys = ["eval_mode", "bba", "acc_all", "bdist_sym_mean_um", "bdist_ref_to_mesh_p95_um",
        "grains_missing_seen", "bba_copy_below", "adjacency_jaccard", "grains_split", "staircase_index",
        "n_cells", "frac_dihedral_below_5", "seconds_total"]
print(json.dumps({k: res.get(k) for k in keys}))
