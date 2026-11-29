"""MR6 voxel-domain sweep. Train on gaps outside the A/B x-y crop, score on bed A (or B).
  uv run python scripts/autoresearch/mr6/run.py A [--beds A,B] [--arms mr4,mr4c,multi,multic,quad]
"""
import sys, json, time, argparse, pickle
import numpy as np
sys.path.insert(0, "scripts/autoresearch/mr6"); sys.path.insert(0, "scripts/autoresearch/mr4")
import zlearn as Z
from vox_lab import load_bed, bba, predict as mr4_predict

ap = argparse.ArgumentParser()
ap.add_argument("--beds", default="A")
ap.add_argument("--arms", default="mr4,mr4c,multi,multic,quad")
ap.add_argument("--nfit", type=int, default=400000)
ap.add_argument("--out", default="runs/mr6")
ap.add_argument("--interior", action="store_true", help="train only where no candidate is outside the sample")
a = ap.parse_args()
import os; os.makedirs(a.out, exist_ok=True)
t0 = time.time()
d = np.load("data/anneal0_4um.npz"); L = d["labels"].astype(np.int32); C = d["conf"]
Y0, Y1, X0, X1 = 70, 250, 85, 265
seen = L[0:69:2]; T = L[1:69:2]; cs = C[0:69:2]
lab, raw = Z.candidates(seen)
conf = np.stack([cs[:-1], cs[1:]], -1)
frame = np.ones(T.shape[1:], bool); frame[Y0:Y1, X0:X1] = False
nval = (lab >= 0).sum(-1)
hit = (lab == T[..., None])
m = frame[None] & (nval >= 2)
print(f"train gaps: {m.sum()} ambiguous voxels, truth reachable {hit[m].any(-1).mean():.4f}, {time.time()-t0:.0f}s", flush=True)
m &= hit.any(-1)
if a.interior:
    m &= ~((lab == 0).any(-1)) & (T > 0)
    print(f"interior rows: {m.sum()}", flush=True)
idx = np.flatnonzero(m.ravel())
rng = np.random.default_rng(0); idx = rng.choice(idx, min(a.nfit, idx.size), replace=False)
labf = lab.reshape(-1, Z.K)[idx]; rawf = raw.reshape((-1,) + raw.shape[3:])[idx]
conff = conf.reshape(-1, 2)[idx]; y = hit.reshape(-1, Z.K)[idx].argmax(-1)
del raw
ARMS = dict(mr4=("mr4", False), mr4c=("mr4", True), multi=("multi", False),
            multic=("multi", True), quad=("quad", True))
models = {}
for arm in a.arms.split(","):
    kind, uc = ARMS[arm]
    F = Z.features(rawf, conff if uc else None, kind)
    t = time.time(); mdl = Z.fit(F, labf >= 0, y); mdl["kind"] = kind; mdl["conf"] = uc
    pr = Z.predict(mdl, F, labf)
    models[arm] = mdl
    print(f"fit {arm:7s} P={F.shape[-1]:3d} loss {mdl['loss']:.4f} train acc(ambig) {(pr == labf[np.arange(len(y)), y]).mean():.4f} {time.time()-t:.0f}s", flush=True)
pickle.dump(models, open(f"{a.out}/models.pkl", "wb"))
rows = []
for bed in a.beds.split(","):
    sub, sp, mk, meta = load_bed(f"runs/in/bed{bed}_even")
    z0 = meta["crop"][0]
    s = sub[::2]; n = len(s)
    cb = C[z0:z0 + sub.shape[0], Y0:Y1, X0:X1][::2]
    lb, rb = Z.candidates(s)
    cfb = np.stack([cb[:-1], cb[1:]], -1)
    full = np.zeros_like(sub)
    full[: 2 * n - 1] = mr4_predict(s, mode="cubic", cap=1, sig=0.8, a=0.1)
    r = dict(bed=bed, zp_cubic=bba(full, sub, mk))
    held = np.zeros(sub.shape[0], bool); held[1:2 * n - 1:2] = True
    tb = sub[1:2 * n - 1:2]
    r["reachable"] = float((lb == tb[..., None]).any(-1)[mk[1:2 * n - 1:2]].mean())
    for arm, mdl in models.items():
        F = Z.features(rb, cfb if mdl["conf"] else None, mdl["kind"])
        full[1:2 * n - 1:2] = Z.predict(mdl, F, lb)
        r[arm] = bba(full, sub, mk)
        np.save(f"{a.out}/pred_{bed}_{arm}.npy", full[1:2 * n - 1:2].astype(np.int32))
    print(json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()}), flush=True)
    rows.append(r)
json.dump(rows, open(f"{a.out}/vox_{'_'.join(a.beds.split(','))}.json", "w"), indent=1)
print(f"done {time.time()-t0:.0f}s")
