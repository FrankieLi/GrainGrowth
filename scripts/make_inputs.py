"""Write mesher inputs (.inr) from a ggm volume: optional crop, layer subsampling, weights.

  uv run python scripts/make_inputs.py data/anneal0_4um.npz runs/in/crop --crop 0:20,100:160,100:160
  uv run python scripts/make_inputs.py data/anneal0_4um.npz runs/in/even --keep-every 2 --sigma 0.004
Crop is z0:z1,y0:y1,x0:x1 in voxels. --keep-every 2 keeps layers 0,2,4.. (held-out build).
Grain labels are relabelled 1..G inside the crop and the map is saved to <prefix>.labelmap.npy.
"""
import argparse
import json
from pathlib import Path

import numpy as np

from ggm.inr import write_inr
from ggm.interp import shape_interpolate
from ggm.voxelize import Volume
from ggm.weights import label_weights

ap = argparse.ArgumentParser()
ap.add_argument("volume")
ap.add_argument("prefix")
ap.add_argument("--crop", default=None)
ap.add_argument("--keep-every", type=int, default=1)
ap.add_argument("--keep-offset", type=int, default=0)
ap.add_argument("--z-interp", type=int, default=1, help="shape-based z upsampling factor (H2)")
ap.add_argument("--sigma", type=float, default=0.0, help="weights blur, mm (0 = no weights)")
a = ap.parse_args()

v = Volume.load(a.volume)
lab = v.labels
org = np.array(v.origin, float)
sp = np.array(v.spacing, float)
box = [0, lab.shape[0], 0, lab.shape[1], 0, lab.shape[2]]
if a.crop:
    sl = tuple(slice(*map(int, s.split(":"))) for s in a.crop.split(","))
    box = [v for s in sl for v in (s.start, s.stop)]
    lab = lab[sl]
    org = org + sp * np.array([s.start for s in sl])
if a.keep_every > 1:
    lab = lab[a.keep_offset::a.keep_every]
    org[0] += sp[0] * a.keep_offset
    sp[0] *= a.keep_every
if a.z_interp > 1:
    lab = shape_interpolate(lab, tuple(sp), a.z_interp)
    sp[0] /= a.z_interp
u = np.unique(lab)
u = u[u > 0]
remap = np.zeros(lab.max() + 1, np.int64)
remap[u] = np.arange(1, len(u) + 1)
lab2 = remap[lab].astype(np.uint16)
Path(a.prefix).parent.mkdir(parents=True, exist_ok=True)
np.save(a.prefix + ".labelmap.npy", u)          # new label i -> original label u[i-1]
write_inr(a.prefix + ".inr", lab2, tuple(sp), tuple(org))
seen = list(range(box[0] + a.keep_offset, box[1], a.keep_every))
meta = dict(volume=a.volume, crop=box, keep_every=a.keep_every, keep_offset=a.keep_offset,
            sigma=a.sigma, z_interp=a.z_interp, layers_seen=seen,
            layers_heldout=[z for z in range(seen[0], seen[-1] + 1) if z not in seen])
Path(a.prefix + ".json").write_text(json.dumps(meta, indent=1))
print(f"{a.prefix}.inr: shape {lab2.shape}, spacing {tuple(sp)}, grains {len(u)}")
if a.sigma > 0:
    w = label_weights(lab2, tuple(sp), a.sigma)
    write_inr(a.prefix + ".weights.inr", w, tuple(sp), tuple(org))
    print(f"{a.prefix}.weights.inr written (sigma {a.sigma} mm)")
