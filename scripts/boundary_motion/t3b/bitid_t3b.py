"""T3b phase 1, step 1: bit-identity of the memory refactor (D-20261130-N147) against the old code
on real placements: per-grain padded bounding boxes in `direct_d1._grain_gradients`, and the
mesh Gaussian smoothing applied face by face (`recon_r2.FaceGaussOperator` in `smooth`).

The old `direct_d1.py` and `recon_r2.py` are read from git (commit e2a86c9, before T3b) into
separate modules. On a T2 placement (runs/t2/aniso, M1c placement 12) and an H1 placement
(runs/h1/t2_aniso, M1c placement 13), states 0 and 1 (h = 4 um, periodic sampling as M1c):
`volume_areas` (l1local, and the smooth arm at sigma_tv 1.0, which reads pair-box slices),
`d1_direct` l1local, and `m1.measure.voxel_faces` (with the old gradients patched in); on the
state-0 mesh (`mesh_r2`, `split_faces`), `smooth` for every arm M1c uses (lap 0.5, lap 0.5 and
1.0 pinned, taubin 0) and two more (lap 2.0: four cached passes; taubin 0.5). Compared value by
value (T2 placement 11 is left out: the mesher times out on it, in M1c and H1).
Output: runs/t3b/bitid.json and docs/boundary_motion/results/t3b_bitid.json.

    uv run --group dev python -W ignore scripts/boundary_motion/t3b/bitid_t3b.py
"""
from __future__ import annotations

import importlib.util
import json
import resource
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

from ggm.motion import direct_d1 as NEW
from ggm.motion import recon_r2 as Q
from ggm.motion.groundtruth import load_state
from ggm.motion.m1 import measure as M

ROOT = Path(__file__).resolve().parents[3]
OLD_COMMIT = "e2a86c9"


def old_module(name="direct_d1"):
    src = subprocess.run(["git", "show", f"{OLD_COMMIT}:python/ggm/motion/{name}.py"],
                         cwd=ROOT, capture_output=True, text=True, check=True).stdout
    path = ROOT / "runs" / "t3b" / f"old_{name}.py"
    src = src.replace("from .evaluate import", "from ggm.motion.evaluate import")
    src = src.replace("from . import recon_r1 as R", "from ggm.motion import recon_r1 as R")
    path.write_text(src)
    spec = importlib.util.spec_from_file_location(f"old_{name}", path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[f"old_{name}"] = mod
    spec.loader.exec_module(mod)
    return mod


SMOOTH_CASES = (((0.5,), "lap", False), ((0.5,), "lap", True), ((1.0,), "lap", True),
                ((0.0,), "taubin", False), ((2.0,), "lap", False), ((0.5,), "taubin", False))


def compare_smooth(old_q, vol, label):
    S = Q.mesh_r2(vol)
    P = Q.split_faces(S)
    checks, t = {}, {"new": 0.0, "old": 0.0}
    for s_h, arm, pin in SMOOTH_CASES:
        out = {}
        for name, mod in (("new", Q), ("old", old_q)):
            t0 = time.perf_counter()
            out[name] = dict(mod.smooth(P, s_h, arm=arm, pin=pin))[s_h[0]].vertices
            t[name] += time.perf_counter() - t0
        checks[f"{arm} {s_h[0]}{' pin' if pin else ''}"] = bool(
            np.array_equal(out["new"], out["old"]))
    return dict(case=label + ", state 0 mesh", vertices=int(len(P.mesh.vertices)),
                faces=int(P.face_of_vertex.max() + 1), checks=checks,
                identical=all(checks.values()), wall_s=t)


def same_dict(a, b):
    return a.keys() == b.keys() and all(a[k] == b[k] for k in a)


def compare(mod_old, vols, label):
    res = dict(case=label, shape=list(vols[0].labels.shape),
               grains=[int(len(np.unique(v.labels[v.labels > 0]))) for v in vols])
    base = int(max(v.labels.max() for v in vols)) + 1
    arms = ("l1local", "smooth")
    t = {}
    out = {}
    for name, mod in (("new", NEW), ("old", mod_old)):
        t0 = time.perf_counter()
        a = [mod.volume_areas(v, arms, base=base, sigma_tv=1.0) for v in vols]
        d = mod.d1_direct(vols[0], vols[1], arms=("l1local",), areas_a=a[0],
                          areas_b=a[1])["l1local"]
        saved = M._grain_gradients
        M._grain_gradients = mod._grain_gradients
        try:
            vf = [M.voxel_faces(v, base) for v in vols]
        finally:
            M._grain_gradients = saved
        t[name] = time.perf_counter() - t0
        out[name] = (a, d, vf)
    (an, dn, vn), (ao, do, vo) = out["new"], out["old"]
    checks = {}
    for k in range(len(vols)):
        for arm in arms:
            checks[f"areas_s{k}_{arm}"] = same_dict(an[k].area[arm], ao[k].area[arm])
        checks[f"voxel_faces_s{k}"] = all(np.array_equal(x, y) for x, y in zip(vn[k], vo[k]))
    checks["d1_pair"] = bool(np.array_equal(dn.face_pair, do.face_pair))
    checks["d1_disp"] = bool(np.array_equal(dn.face_displacement, do.face_displacement,
                                            equal_nan=True))
    checks["d1_area"] = bool(np.array_equal(dn.meta["area"], do.meta["area"], equal_nan=True))
    res.update(checks=checks, identical=all(checks.values()),
               faces=[len(x.area["l1local"]) for x in an], wall_s=t)
    return res


def main():
    mod_old = old_module()
    old_q = old_module("recon_r2")
    h = 0.004
    rows = []
    for label, d, seed in (("T2 aniso (seed 21), M1c placement 12", "runs/t2/aniso", 12),
                           ("H1 T2 aniso (seed 41), M1c placement 13", "runs/h1/t2_aniso", 13)):
        states = [load_state(ROOT / d / f"t2_aniso_s{k}") for k in (0, 1)]
        vols = M.measure_volumes(states, seed, h)
        r = compare(mod_old, vols, label)
        print(json.dumps(r), flush=True)
        rows.append(r)
        r = compare_smooth(old_q, vols[0], label)
        print(json.dumps(r), flush=True)
        rows.append(r)
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    out = dict(old_commit=OLD_COMMIT, cases=rows, all_identical=all(r["identical"] for r in rows),
               peak_rss_gb=peak / 1e9 if sys.platform == "darwin" else peak / 1e6)
    txt = json.dumps(out, indent=1) + "\n"
    (ROOT / "runs" / "t3b" / "bitid.json").write_text(txt)
    (ROOT / "docs" / "boundary_motion" / "results" / "t3b_bitid.json").write_text(txt)
    print("all identical:", out["all_identical"])
    sys.exit(0 if out["all_identical"] else 1)


if __name__ == "__main__":
    main()
