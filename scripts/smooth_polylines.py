"""Smooth junction polylines (H3, the old BoundaryPointProcessor idea) for --features-file.

  uv run python scripts/smooth_polylines.py in.polylines.txt out.polylines.txt --sigma 0.004 [--spacing 0]

1. Chain polylines through endpoints shared by exactly two polylines (degree-2 nodes), so a
   triple line is one curve between true junction nodes (quad points, sample surface).
2. Gaussian smoothing of each chain along arc length (std `sigma`, mm); chain ends fixed.
   Closed loops are smoothed periodically.
3. Optional resampling at `spacing` (mm).
"""
import argparse
from collections import defaultdict

import numpy as np


def read(fn):
    out = []
    for line in open(fn):
        v = line.split()
        if not v:
            continue
        n = int(v[0])
        out.append(np.array(v[1:1 + 3 * n], float).reshape(n, 3))
    return out


def write(fn, pls):
    with open(fn, "w") as f:
        for p in pls:
            f.write(str(len(p)) + " " + " ".join(f"{x:.10g}" for x in p.ravel()) + "\n")


def chain(pls, tol=1e-7):
    key = lambda p: tuple(np.round(p / tol).astype(np.int64))
    ends = defaultdict(list)
    for i, p in enumerate(pls):
        ends[key(p[0])].append((i, 0))
        ends[key(p[-1])].append((i, 1))
    used = np.zeros(len(pls), bool)
    out = []
    for i in range(len(pls)):
        if used[i]:
            continue
        used[i] = True
        cur = pls[i].copy()
        for side in (1, 0):  # grow at the end, then at the start
            while True:
                k = key(cur[-1] if side else cur[0])
                nb = [(j, e) for j, e in ends[k] if not used[j]]
                if len(ends[k]) != 2 or not nb:
                    break
                j, e = nb[0]
                used[j] = True
                q = pls[j] if (e == 0) == bool(side) else pls[j][::-1]
                cur = np.vstack([cur, q[1:]]) if side else np.vstack([q[:-1], cur])
        out.append(cur)
    return out


def smooth(p, sigma):
    if len(p) < 3 or sigma <= 0:
        return p
    closed = np.allclose(p[0], p[-1])
    s = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))])
    q = p.copy()
    if closed:
        L = s[-1]
        for i in range(len(p) - 1):
            d = np.abs(s[:-1] - s[i])
            d = np.minimum(d, L - d)
            w = np.exp(-0.5 * (d / sigma) ** 2)
            q[i] = (w[:, None] * p[:-1]).sum(0) / w.sum()
        q[-1] = q[0]
    else:
        for i in range(1, len(p) - 1):
            # shrink the window near the fixed ends so the ends do not pull the curve
            h = min(sigma, s[i], s[-1] - s[i])
            if h <= 0:
                continue
            w = np.exp(-0.5 * ((s - s[i]) / h) ** 2) * (np.abs(s - s[i]) <= 3 * h)
            q[i] = (w[:, None] * p).sum(0) / w.sum()
    return q


def resample(p, spacing):
    if spacing <= 0 or len(p) < 2:
        return p
    s = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))])
    n = max(2, int(np.ceil(s[-1] / spacing)) + 1)
    t = np.linspace(0, s[-1], n)
    return np.stack([np.interp(t, s, p[:, k]) for k in range(3)], 1)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("inp")
    ap.add_argument("out")
    ap.add_argument("--sigma", type=float, default=0.004)
    ap.add_argument("--spacing", type=float, default=0.0)
    a = ap.parse_args()
    pls = read(a.inp)
    ch = chain(pls)
    sm = [resample(smooth(c, a.sigma), a.spacing) for c in ch]
    write(a.out, sm)
    print(f"{len(pls)} polylines -> {len(ch)} chains; points {sum(map(len, pls))} -> {sum(map(len, sm))}")
