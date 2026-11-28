"""MR4: from a held-out input (make_inputs.py --keep-every 2), write a new input whose gaps
are filled by ggm.zpredict (boundaries placed between layers). Reads only the seen layers.

  uv run python scripts/autoresearch/mr4/make_zp_inputs.py runs/in/bedA_even runs/in/bedA_even_zp \
      [--cap 1 --sigma 0.8 --a 0.1 --linear]
The .json and .labelmap.npy are copied, so evaluate.py scores the new mesh the same way.
"""
import argparse, json, shutil, time
from pathlib import Path
import numpy as np
from ggm.inr import write_inr
from ggm.voxelize import Volume
from ggm.zpredict import predict_between

ap = argparse.ArgumentParser()
ap.add_argument("src"); ap.add_argument("dst")
ap.add_argument("--cap", type=float, default=1.0)
ap.add_argument("--sigma", type=float, default=0.8)
ap.add_argument("--a", type=float, default=0.1)
ap.add_argument("--linear", action="store_true")
a = ap.parse_args()
t = time.time()
meta = json.loads(Path(a.src + ".json").read_text())
assert meta["keep_every"] == 2 and meta.get("z_interp", 1) == 1
v = Volume.load(meta["volume"])
z0, z1, y0, y1, x0, x1 = meta["crop"]
seen = v.labels[meta["layers_seen"], y0:y1, x0:x1]          # the mesher's layers only
u = np.load(a.src + ".labelmap.npy")
remap = np.zeros(int(v.labels.max()) + 1, np.int64); remap[u] = np.arange(1, len(u) + 1)
lab = remap[seen].astype(np.uint16)
out = predict_between(lab, a.cap, a.sigma, a.a, cubic=not a.linear)
sp = np.array(v.spacing, float)
org = np.array(v.origin, float) + sp * np.array([meta["layers_seen"][0], y0, x0])
write_inr(a.dst + ".inr", out, tuple(sp), tuple(org))
shutil.copy(a.src + ".labelmap.npy", a.dst + ".labelmap.npy")
meta["zpredict"] = dict(cap=a.cap, sigma=a.sigma, a=a.a, cubic=not a.linear, seconds=time.time() - t)
Path(a.dst + ".json").write_text(json.dumps(meta, indent=1))
print(f"{a.dst}.inr: shape {out.shape}, {time.time() - t:.1f} s")
