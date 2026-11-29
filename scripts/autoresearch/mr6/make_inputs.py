"""MR6: write a mesher input whose gaps hold the learned prediction (runs/mr6/<run>/pred_<bed>_<arm>.npy).
  uv run python scripts/autoresearch/mr6/make_inputs.py runs/in/bedA_even runs/mr6/main/pred_A_quad.npy runs/in/bedA_even_zl
"""
import sys, json, shutil
from pathlib import Path
import numpy as np
from ggm.inr import write_inr
from ggm.voxelize import Volume
src, pred, dst = sys.argv[1:4]
meta = json.loads(Path(src + ".json").read_text())
v = Volume.load(meta["volume"]); z0, z1, y0, y1, x0, x1 = meta["crop"]
seen = v.labels[meta["layers_seen"], y0:y1, x0:x1]
mid = np.load(pred)
u = np.load(src + ".labelmap.npy")
remap = np.zeros(int(v.labels.max()) + 1, np.int64); remap[u] = np.arange(1, len(u) + 1)
n = len(seen); assert mid.shape[0] == n - 1
full = np.zeros((2 * n - 1,) + seen.shape[1:], np.int64); full[::2] = seen; full[1::2] = mid
assert set(np.unique(full).tolist()) <= set(u.tolist()) | {0}
out = remap[full].astype(np.uint16)
sp = np.array(v.spacing, float)
org = np.array(v.origin, float) + sp * np.array([meta["layers_seen"][0], y0, x0])
write_inr(dst + ".inr", out, tuple(sp), tuple(org))
shutil.copy(src + ".labelmap.npy", dst + ".labelmap.npy")
meta["zlearn"] = dict(pred=pred); Path(dst + ".json").write_text(json.dumps(meta, indent=1))
print(dst, out.shape)
