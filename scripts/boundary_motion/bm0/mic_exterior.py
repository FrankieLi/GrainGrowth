import sys, numpy as np
sys.path.insert(0,"python")
from ggm.mic import read_mic, layer_files
files = layer_files("/Users/sfli/Research/CMU/Ni/Anneal0.mic")
for k,p in files[::10]+[files[-1]]:
    m=read_mic(p); c=m.centroids()*1000
    good = m.conf>=0.5
    cen = np.median(c[good],0); r=np.hypot(*(c-cen).T)
    out = r>560
    print(f"z{k}: n={len(r)}, beyond 560um: {out.sum()} (conf median {np.median(m.conf[out]) if out.any() else float('nan'):.2f}, rmax {r.max():.0f}); "
          f"conf<0.5 total {(~good).sum()}; r95 of conf>=0.5: {np.percentile(r[good],99.5):.0f}")
