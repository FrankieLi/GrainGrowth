"""MR4 voxel-domain lab: score label-field predictors of the held-out layers before meshing."""
import sys, json, time
import numpy as np
from scipy import ndimage
from ggm.voxelize import Volume
from ggm.fidelity import boundary_band

def load_bed(prefix):
    meta = json.load(open(prefix + ".json"))
    ref = Volume.load(meta["volume"])
    z0, z1, y0, y1, x0, x1 = meta["crop"]
    sub = ref.labels[z0:z1, y0:y1, x0:x1]
    sp = np.array(ref.spacing, float)
    band = boundary_band(sub, sp, 0.004)
    inner = np.zeros_like(band); inner[1:-1, 1:-1, 1:-1] = True
    held = np.array([z - z0 for z in meta["layers_heldout"]])
    zsel = np.zeros(sub.shape[0], bool); zsel[held] = True
    m = band & inner & zsel[:, None, None]
    return sub, sp, m, meta

def bba(pred_full, sub, m):
    return float((pred_full[m] == sub[m]).mean())

def sd2d(mask, cap):
    if not mask.any():
        return None
    o = ndimage.distance_transform_edt(~mask); i = ndimage.distance_transform_edt(mask)
    return np.clip(o - i + np.where(mask, 0.5, -0.5), -cap, cap).astype(np.float32)

def predict(seen, mode="lin", cap=10.0, absent=None, sig=0.0, a=1/16):
    """seen: (n, ny, nx) labels. returns (2n-1, ny, nx): seen layers kept, mid layers predicted.
    Field per grain per layer: 2D signed distance in voxels (neg inside). modes: lin, cubic."""
    n, ny, nx = seen.shape
    absent = cap if absent is None else absent
    out = np.zeros((2 * n - 1, ny, nx), seen.dtype); out[::2] = seen
    best = np.full((n - 1, ny, nx), np.inf, np.float32)
    mid = np.zeros((n - 1, ny, nx), seen.dtype)
    pad = int(cap + 3 * sig) + 2
    objs = ndimage.find_objects(seen)
    labels = [(i + 1, s) for i, s in enumerate(objs) if s is not None]
    if (seen == 0).any():
        labels.append((0, (slice(0, n), slice(0, ny), slice(0, nx))))
    for g, sl in labels:
        ys = slice(max(0, sl[1].start - pad), min(ny, sl[1].stop + pad))
        xs = slice(max(0, sl[2].start - pad), min(nx, sl[2].stop + pad))
        ka, kb = max(0, sl[0].start - 2), min(n, sl[0].stop + 2)
        shp = (ys.stop - ys.start, xs.stop - xs.start)
        sd = []
        for k in range(ka, kb):
            d = sd2d(seen[k, ys, xs] == g, cap)
            d = np.full(shp, absent, np.float32) if d is None else d
            if sig > 0:
                d = ndimage.gaussian_filter(d, sig)
            sd.append(d)
        sd = np.stack(sd)
        for i in range(len(sd) - 1):
            k = ka + i
            if mode == "cubic":
                a_ = sd[max(i - 1, 0)]; d = sd[min(i + 2, len(sd) - 1)]
                v = (0.5 + a) * (sd[i] + sd[i + 1]) - a * (a_ + d)
            else:
                v = 0.5 * (sd[i] + sd[i + 1])
            b = best[k, ys, xs]; w = v < b
            b[w] = v[w]; mid[k, ys, xs][w] = g
    out[1::2] = mid
    return out

if __name__ == "__main__":
    sub, sp, m, meta = load_bed(sys.argv[1])
    seen = sub[::2]
    full = np.zeros_like(sub)
    def score(name, p):
        full[: p.shape[0]] = p
        print(f"{name:40s} {bba(full, sub, m):.4f}", flush=True)
    cp = np.repeat(seen, 2, axis=0)[: 2 * len(seen) - 1]
    score("copy below", cp)
    for mode in ("lin", "cubic"):
        for cap in (3, 10):
            for sig in (0, 1.0):
                t = time.time()
                score(f"sd {mode} cap{cap} sig{sig}", predict(seen, mode, cap, sig=sig))
