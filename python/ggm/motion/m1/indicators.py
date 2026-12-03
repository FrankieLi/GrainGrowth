"""M1b measurement: curvature indicators, grain integrals and displacement arms on a sequence
of measured volumes. One code path for the exact beds (T0 caps and double bubbles, T1v, T1g)
and for T2, so the frozen calibration applies to exactly what T2 is measured with.

Per state:
- D3 off at r 1.5 h and 2 h (balls of r and 2 r free of a third grain, D-N47), face means
  with the number of valid points;
- rim-identity face curvature (`geom.rim_curvature`) on the split mesh, arms `raw` (mesher
  vertices), `lap05p` and `lap1p` (Gaussian smoothing at 0.5 h or 1 h, junction vertices
  pinned so the rim stays put), with face area and projected-area ratio q;
- mesh taubin (s = 0) jet curvature at 2 h, mean over vertices at least 2 h from the rim
  (the S1 companion, as M1);
- grain integrals for MacPherson-Srolovitz (`geom.grain_integrals`) and voxel volumes.
Per interval:
- D1 l1local displacement;
- mesh lap (s = 0.5 h, S1 default) ray displacement, three rules: `piece` (reject only rays
  reaching a different piece of the same pair), `cap3h` (M1's 3 h ray-length cap), `none`.

Lengths in mm.
"""
from __future__ import annotations

import time

import numpy as np

from .. import direct_d3 as d3
from .. import recon_r2 as Q
from ..direct_d1 import d1_direct, volume_areas
from . import geom
from .measure import INTERIOR_H, S_DISP, capped_ray, interior_mask

D3_RADII = (1.5, 2.0, 3.0, 4.0)
D3_COLS = (1.5, 2.0)
RIM_ARMS = {"raw": (0.0, False), "lap05p": (0.5, True), "lap1p": (1.0, True)}
RAY_RULES = ("piece", "cap3h", "none")


def state_indicators(vol, seed: int = 0, *, mesh: bool = True) -> tuple[dict, object]:
    """Indicators of one measured volume. Returns (record, lap-smoothed split mesh for the
    displacement arms or None)."""
    h = float(np.max(vol.spacing))
    lab = vol.labels
    gid, cnt = np.unique(lab[lab > 0], return_counts=True)
    pc = d3.point_curvature(lab, vol.spacing, vol.origin, list(D3_RADII))
    kap = pc.kappa("off")
    fp, mean, nval, npts = d3.face_means(pc, kap)
    cols = [int(np.flatnonzero(np.isclose(pc.radii_vox, r))[0]) for r in D3_COLS]
    rec = dict(grain_id=gid, grain_vol=cnt * float(np.prod(vol.spacing)),
               d3_pair=np.asarray(fp, np.int64),
               d3_kappa={r: mean[:, c] for r, c in zip(D3_COLS, cols)},
               d3_nvalid={r: nval[:, c] for r, c in zip(D3_COLS, cols)}, d3_npts=npts)
    del pc
    if not mesh:
        return rec, None
    S = Q.mesh_r2(vol)
    P = Q.split_faces(S)
    rec["rim"] = {}
    for arm, (s, pin) in RIM_ARMS.items():
        M = P.mesh if s <= 0 else dict(Q.smooth(P, (s,), arm="lap", pin=pin))[s]
        rec["rim"][arm] = geom.rim_curvature(M)
    M = dict(Q.smooth(P, (0.0,), arm="taubin"))[0.0]
    o, info = Q.curvature_output(P, M, 2 * h, name="mesh-taubin",
                                 rng=np.random.default_rng(seed))
    inner = interior_mask(P, h, INTERIOR_H)[info["idx"]]
    kin = np.where(inner, info["kappa"], np.nan)
    rec["mesh_pair"] = np.asarray(o.face_pair, np.int64)
    rec["mesh_kappa"] = Q.face_mean(P.face_of_vertex[info["idx"]], kin, info["area"],
                                    len(o.face_pair))
    rec["mesh_nin"] = np.bincount(P.face_of_vertex[info["idx"]][inner & np.isfinite(kin)],
                                  minlength=len(o.face_pair))
    rec["grains"] = geom.grain_integrals(S)
    sm = dict(Q.smooth(P, (S_DISP,), arm="lap"))[S_DISP]
    return rec, sm


def interval_disp(volA, volB, smA, smB, base: int, areas=None) -> dict:
    """Displacement arms of one interval (A earlier)."""
    h = float(np.max(volA.spacing))
    areas = areas or (volume_areas(volA, ("l1local",), base=base),
                      volume_areas(volB, ("l1local",), base=base))
    o = d1_direct(volA, volB, arms=("l1local",), areas_a=areas[0], areas_b=areas[1])["l1local"]
    out = dict(d1_pair=np.asarray(o.face_pair, np.int64),
               d1_disp=np.asarray(o.face_displacement),
               d1_net=np.asarray(o.meta["net_volume"]), d1_area=np.asarray(o.meta["area"]))
    if smA is not None:
        pr, d, rej, npa, npb = geom.piece_ray(smA, smB)
        out.update(mesh_pair=pr, mesh_disp={"piece": d}, mesh_rej=rej, mesh_npa=npa,
                   mesh_npb=npb)
        pr2, d2, drop = capped_ray(smA, smB, 3.0 * h)
        assert np.array_equal(pr, pr2)
        out["mesh_disp"]["cap3h"] = d2
        out["mesh_drop3h"] = drop
        out["mesh_disp"]["none"] = _plain_ray(smA, smB)
    return out


def _plain_ray(A, B) -> np.ndarray:
    outs, _ = Q.displacement(A, B)
    return np.asarray(outs["ray"].face_displacement)


def measure_sequence(vols, seed: int, *, mesh: bool = True) -> dict:
    """All M1b arms on one placement's measured volumes."""
    t0 = time.perf_counter()
    base = int(max(v.labels.max() for v in vols)) + 1
    out = dict(seed=seed, h=float(np.max(vols[0].spacing)), base=base, states=[],
               intervals=[], wall={})
    sms = []
    for k, v in enumerate(vols):
        rec, sm = state_indicators(v, seed * 100 + k, mesh=mesh)
        rec["k"] = k
        out["states"].append(rec)
        sms.append(sm)
    out["wall"]["states"] = time.perf_counter() - t0
    t1 = time.perf_counter()
    areas = [volume_areas(v, ("l1local",), base=base) for v in vols]
    for k in range(1, len(vols)):
        iv = interval_disp(vols[k - 1], vols[k], sms[k - 1], sms[k], base,
                           (areas[k - 1], areas[k]))
        iv["k"] = k
        out["intervals"].append(iv)
    out["wall"]["intervals"] = time.perf_counter() - t1
    out["wall"]["total"] = time.perf_counter() - t0
    return out
