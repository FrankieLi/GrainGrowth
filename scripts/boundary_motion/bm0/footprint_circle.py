import numpy as np
from scipy import ndimage as ndi
d = np.load("data/anneal0_4um.npz")
print({k: (d[k].shape, d[k].dtype) for k in d.files})
L = d["labels"]; C = d["conf"] if "conf" in d.files else None
print("label min/max", L.min(), L.max(), "bg frac", (L<=0).mean())
for z in [0, 10, 21, 30, 42, 50, 69]:
    m = L[z] > 0
    m = ndi.binary_fill_holes(m)
    lab, n = ndi.label(m); sz = ndi.sum(m, lab, range(1, n+1)); m = lab == (1+np.argmax(sz))
    yy, xx = np.nonzero(m); cy, cx = yy.mean(), xx.mean()
    edge = m & ~ndi.binary_erosion(m)
    ey, ex = np.nonzero(edge)
    r = np.hypot(ey-cy, ex-cx)*4; th = np.arctan2(ey-cy, ex-cx)
    bins = np.linspace(-np.pi, np.pi, 37); rb = [r[(th>=a)&(th<b)].max() for a,b in zip(bins[:-1],bins[1:])]
    # circle fit (algebraic)
    A = np.c_[2*ex, 2*ey, np.ones_like(ex)]; sol = np.linalg.lstsq(A, ex**2+ey**2, rcond=None)[0]
    R = np.sqrt(sol[2]+sol[0]**2+sol[1]**2)*4
    res = np.hypot(ex-sol[0], ey-sol[1])*4 - R
    # how close is footprint to array border
    print(f"z{z}: area-eq diam {2*np.sqrt(m.sum()/np.pi)*4:.0f} um, circle R {R:.0f} um, rms resid {res.std():.1f} um, "
          f"edge r per 10deg min/max {min(rb):.0f}/{max(rb):.0f}, bbox y[{yy.min()},{yy.max()}] x[{xx.min()},{xx.max()}] of {L.shape[1:]}")
    if C is not None:
        ring = ndi.binary_dilation(edge, iterations=2) & m
        print(f"     conf: interior median {np.median(C[z][m & ~ring]):.3f}, edge-ring median {np.median(C[z][ring]):.3f}")
