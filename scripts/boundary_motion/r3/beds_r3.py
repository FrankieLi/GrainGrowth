"""R3 beds: the T1 junction geometries written as groundtruth (fine labels at 0.8 um).

Cases (all 256 um boxes, 6 states one interval apart, the T1 / T1v bed settings):
- tricrystal: equal-energy grim reaper, triple line climbing 4 um per interval (T1);
- herring: the same with gamma(1-2) = 1.2 gamma(arms) and half the mobility on 1-2, dihedral
  angles 126.87, 126.87, 106.26 degrees (T1v item 3; started on its own steady profile);
- four_grains: prescribed spatially varying flow, 4 triple lines and 1 quadruple point (T1);
- voronoi: 9-grain power diagram with compatible constant face speeds (T1);
- voronoi_driven: the cluster under M gamma kappa + c_ij, c_ij random in (-4, 4) um (T1v, N41).

    uv run --group dev python -W ignore scripts/boundary_motion/r3/beds_r3.py --out runs/r3/beds

Writes <out>/<case>/<case>_s<k>.{json,npz}. Runtimes to stdout only.
"""
from __future__ import annotations

import argparse
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from ggm.motion.fronttrack import geometries as G
from ggm.motion.fronttrack import run, write_run

UM = 1e-3
TIMES = np.arange(6.0)
CASES = ("tricrystal", "herring", "four_grains", "voronoi", "voronoi_driven")


def build(name):
    if name == "herring":
        net = G.tricrystal(gamma_v=1.2, m_v_ratio=0.5)
        net.name = "herring"
        return net
    if name == "voronoi_driven":
        return G.voronoi_curvature(m_gamma=100 * UM * UM, c_max=4 * UM)
    return getattr(G, name)()


def one(args):
    name, out = args
    t0 = time.perf_counter()
    net = build(name)
    snaps = run(net, TIMES)
    write_run(net, snaps, Path(out) / name)
    return name, time.perf_counter() - t0


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="runs/r3/beds")
    ap.add_argument("--only", default=",".join(CASES))
    ap.add_argument("--jobs", type=int, default=3)
    a = ap.parse_args()
    names = [n for n in a.only.split(",") if n]
    with ProcessPoolExecutor(max_workers=max(1, a.jobs)) as ex:
        for name, s in ex.map(one, [(n, a.out) for n in names]):
            print(f"{name}: {s:.1f} s", flush=True)


if __name__ == "__main__":
    main()
