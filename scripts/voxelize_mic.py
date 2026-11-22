"""mic layers -> segmented grain-label volume (.npz).

Example:
  uv run python scripts/voxelize_mic.py /Users/sfli/Research/CMU/Ni/Anneal0.mic data/anneal0_4um.npz
"""
import argparse
import time

import numpy as np

from ggm.voxelize import build_orientation_volume, segment

ap = argparse.ArgumentParser()
ap.add_argument("folder")
ap.add_argument("out")
ap.add_argument("--dz", type=float, default=0.004, help="layer spacing, mm")
ap.add_argument("--pixel", type=float, default=0.004, help="in-plane voxel size, mm")
ap.add_argument("--min-conf", type=float, default=0.3)
ap.add_argument("--max-mis", type=float, default=0.5, help="segmentation threshold, deg")
ap.add_argument("--min-grain", type=int, default=8, help="smallest grain kept, voxels")
ap.add_argument("--majority", type=int, default=2)
a = ap.parse_args()

t = time.time()
vol = build_orientation_volume(a.folder, dz=a.dz, pixel=a.pixel, min_conf=a.min_conf, verbose=False)
print(f"rasterized {vol.quat.shape[:3]} in {time.time()-t:.0f}s", flush=True)
vol = segment(vol, max_mis_deg=a.max_mis, min_grain_voxels=a.min_grain, n_majority=a.majority)
lab = vol.labels
u, c = np.unique(lab[lab > 0], return_counts=True)
print(f"grains: {len(u)}, in-sample voxels: {(lab>0).sum()}, median grain {np.median(c):.0f} vox, "
      f"largest {c.max()}; total {time.time()-t:.0f}s")
vol.save(a.out, with_orient=True)
