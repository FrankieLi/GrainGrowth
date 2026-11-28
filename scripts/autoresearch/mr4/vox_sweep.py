import sys, numpy as np
sys.path.insert(0, "scripts/autoresearch/mr4")
from vox_lab import *
sub, sp, m, meta = load_bed(sys.argv[1])
seen = sub[::2]; full = np.zeros_like(sub)
def score(name, p):
    full[: p.shape[0]] = p
    print(f"{name:40s} {bba(full, sub, m):.4f}", flush=True)


from ggm.fidelity import _face_pairs
def pairs(lab):
    out=set()
    for ax,a,b,mm in _face_pairs(lab):
        q=np.unique(np.sort(np.stack([a[mm],b[mm]],1),1),axis=0); out|=set(map(tuple,q.tolist()))
    return out
R=pairs(sub)
def jac(p):
    P=pairs(p); return len(R&P)/len(R|P), len(P-R), len(R-P)
print("seen stack", jac(seen))
for nm,kw in [("lin cap10",dict(mode="lin",cap=10)),("cubic cap1 s.8",dict(mode="cubic",cap=1,sig=.8,a=.1)),("lin cap1 s.8",dict(mode="lin",cap=1,sig=.8))]:
    p=predict(seen,**kw); score(nm,p); print(jac(p))
    u=set(np.unique(seen).tolist()); print("missing", len(u-set(np.unique(p).tolist())))
