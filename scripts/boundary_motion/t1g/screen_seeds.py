"""T1g bed screen (D-20261130-N100), reconstructed after the fact.

Stage 1: draws 5 to 50 of `gbpd.make_bed`, grain-pair face set and grain connectivity at 11
times in [0, 5] on a 4 um label grid; a draw passes when the face set never changes, every
grain is one periodic component and no grain touches its own copy.
Stage 2: the passing draws, the same check at 21 times on a 2 um grid; the smallest face
(voxel faces at 2 um) over the 21 times.
Stage 3: the stage 2 passers, RMS face mean speed and RMS curvature at the 6 integer times
(edge 4 um face meshes).

Reproduce (a few minutes on 3 cores):
    uv run --group dev python -W ignore scripts/boundary_motion/t1g/screen_seeds.py \
        --out runs/t1g_screen
Writes <out>/screen.csv and prints the table.
"""
from __future__ import annotations

import argparse
import csv
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from ggm.motion import gbpd as G

SEEDS = range(5, 51)


def check(seed, times, spacing):
    g = G.make_bed(seed)
    sets, mins, ok = [], [], True
    for t in times:
        T = G.topology(g, t, spacing, components=True)
        sets.append(frozenset(T["faces"]))
        mins.append(min(T["count"].values()))
        if T["self_faces"] or any(c != 1 for c in T["components"].values()):
            ok = False
    ok = ok and len(set(sets)) == 1
    return dict(seed=seed, passed=ok, faces=len(sets[0]), min_count=int(min(mins)))


def stage1(seed):
    return check(seed, np.linspace(0, 5, 11), 4.0)


def stage2(seed):
    return check(seed, np.linspace(0, 5, 21), 2.0)


def stage3(seed):
    g = G.make_bed(seed)
    v, k = [], []
    for t in range(6):
        sn = G.snapshot(g, float(t), edge=4.0)
        v.append(sn.flux / sn.area)
        k.append(sn.kappa)
    v, k = np.concatenate(v), np.concatenate(k)
    return dict(seed=seed, speed_rms_um=float(np.sqrt(np.nanmean(v ** 2))),
                kappa_rms_per_um=float(np.sqrt(np.nanmean(k ** 2))))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="runs/t1g_screen")
    ap.add_argument("--jobs", type=int, default=3)
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    with Pool(args.jobs) as pool:
        s1 = {r["seed"]: r for r in pool.map(stage1, SEEDS)}
        p1 = [s for s, r in s1.items() if r["passed"]]
        s2 = {r["seed"]: r for r in pool.map(stage2, p1)}
        p2 = [s for s, r in s2.items() if r["passed"]]
        s3 = {r["seed"]: r for r in pool.map(stage3, p2)}
    cols = ("seed", "pass_4um_11", "faces", "min_count_4um", "pass_2um_21", "min_count_2um",
            "speed_rms_um", "kappa_rms_per_um")
    rows = []
    for s in SEEDS:
        a, b, c = s1[s], s2.get(s, {}), s3.get(s, {})
        rows.append((s, a["passed"], a["faces"], a["min_count"], b.get("passed", ""),
                     b.get("min_count", ""), c.get("speed_rms_um", ""),
                     c.get("kappa_rms_per_um", "")))
    with open(out / "screen.csv", "w", newline="") as fh:
        w = csv.writer(fh, lineterminator="\n")
        w.writerow(cols)
        w.writerows(rows)
    print(",".join(cols))
    for r in rows:
        print(",".join(f"{x:.4g}" if isinstance(x, float) else str(x) for x in r))


if __name__ == "__main__":
    main()
