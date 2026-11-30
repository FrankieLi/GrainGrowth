"""O1: re-voxelize Anneal0 with the old and the fixed cubic group from one rasterization.

Same steps and defaults as scripts/voxelize_mic.py (min_conf 0.3, 0.5 deg, 8 voxels, 2 majority
passes). The old misorientation code is a copy of ggm/orient.py before the fix, loaded from a file
(git show <rev>:python/ggm/orient.py > runs/o1/orient_old.py).

  uv run python scripts/boundary_motion/o1/revoxelize.py /Users/sfli/Research/CMU/Ni/Anneal0.mic \
      runs/o1/orient_old.py runs/o1
"""
import argparse
import copy
import importlib.util
import time
from pathlib import Path

import numpy as np

import ggm.voxelize as vx
from ggm.orient import misorientation_deg as mis_new

ap = argparse.ArgumentParser()
ap.add_argument("folder")
ap.add_argument("old_orient")
ap.add_argument("outdir")
a = ap.parse_args()
out = Path(a.outdir)
out.mkdir(parents=True, exist_ok=True)

spec = importlib.util.spec_from_file_location("orient_old", a.old_orient)
old = importlib.util.module_from_spec(spec)
spec.loader.exec_module(old)

t = time.time()
base = vx.build_orientation_volume(a.folder, dz=0.004, pixel=0.004, min_conf=0.3, verbose=False)
print(f"rasterized {base.quat.shape[:3]} in {time.time()-t:.0f}s", flush=True)
for name, fn in (("old", old.misorientation_deg), ("new", mis_new)):
    vx.misorientation_deg = fn          # segment() looks the name up in ggm.voxelize
    vol = vx.segment(copy.deepcopy(base), max_mis_deg=0.5, min_grain_voxels=8, n_majority=2)
    lab = vol.labels
    u, c = np.unique(lab[lab > 0], return_counts=True)
    print(f"{name}: grains {len(u)}, in-sample voxels {(lab > 0).sum()}, "
          f"total {time.time()-t:.0f}s", flush=True)
    vol.save(out / f"anneal0_4um_{name}.npz", with_orient=True)
