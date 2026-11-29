import sys, numpy as np
sys.path.insert(0, "python")
from ggm.mic import read_mic, layer_files
D = "/Users/sfli/Research/CMU/Ni/Anneal0.mic"
files = layer_files(D)
print("layers", len(files), "indices", files[0][0], "..", files[-1][0])
rows = []
for k, p in files:
    m = read_mic(p)
    c = m.centroids()*1000  # um
    ok = m.conf > 0
    cen = np.median(c, 0)
    r = np.hypot(*(c - cen).T)
    rows.append((k, len(m.conf), m.side0, np.unique(m.gen).tolist(), cen[0], cen[1],
                 r.max(), np.percentile(r, 99), (m.conf<0.3).mean(), np.median(m.conf),
                 c[:,0].min(), c[:,0].max(), c[:,1].min(), c[:,1].max()))
for r in rows[::7]+[rows[-1]]:
    print("z%-3d n=%d L=%.3f gen=%s cen=(%.0f,%.0f) rmax=%.0f r99=%.0f lowconf=%.3f medconf=%.3f x[%.0f,%.0f] y[%.0f,%.0f]" % r)
