"""Snapshots of a front-tracker run as groundtruth states (I0 format) with fine labels."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from ..groundtruth import (FaceTable, FineLabels, Grains, GroundTruthState, Junctions,
                           PatchMesh, save_state)
from .evolve import Snapshot
from .labels import rasterize
from .network import Network

FINE_SPACING = 0.8e-3      # mm; 4 um / 5, so h = 4 um voxel centres are fine voxel centres


def junctions(net: Network, snap: Snapshot) -> Junctions:
    chains = net.chains()
    pts = [snap.X[c] for _, c in chains]
    vel = [snap.U[c] for _, c in chains]
    three = [(g, k) for k, (g, _) in enumerate(chains) if len(g) == 3]
    off = np.zeros(len(three) + 1, np.int64)
    for q, (_, k) in enumerate(three):
        off[q + 1] = off[q] + len(pts[k])
    qp = net.quad_points
    qg = np.zeros((len(qp), 4), np.int64)
    fidx = [np.unique(net.pairs[net.corner_f[net.corner_v == v]]) for v in qp]
    for q, g in enumerate(fidx):
        qg[q] = g[:4]
    return Junctions(
        tl_grains=np.array([g for g, _ in three], np.int64).reshape(-1, 3), tl_offsets=off,
        tl_points=np.concatenate([pts[k] for _, k in three]) if three else np.zeros((0, 3)),
        tl_velocity=np.concatenate([vel[k] for _, k in three]) if three else np.zeros((0, 3)),
        qp_grains=qg, qp_position=snap.X[qp].reshape(-1, 3),
        qp_velocity=snap.U[qp].reshape(-1, 3))


def to_state(net: Network, snap: Snapshot, *, fine_spacing: float | None = FINE_SPACING,
             time_unit: str = "interval", prev_id: str | None = None,
             state_id: str | None = None) -> GroundTruthState:
    """Groundtruth state of one snapshot. `fine_spacing=None` skips the label grid."""
    faces = FaceTable.empty_like_pairs(net.pairs)
    faces.area[:] = snap.face_area
    faces.velocity[:] = snap.face_velocity
    faces.curvature[:] = snap.face_curvature
    faces.displacement[:] = snap.face_displacement
    cd = np.array([l.curvature_driven for l in net.laws])
    faces.M[:] = np.where(cd, net.face_M, np.nan)
    faces.gamma[:] = np.where(cd, net.face_gamma, np.nan)
    faces.plane[:] = snap.face_plane
    mesh = PatchMesh(vertices=snap.X, triangles=net.tris, tri_face=net.tri_face,
                     tri_velocity=snap.tri_velocity, tri_curvature=snap.tri_curvature,
                     tri_displacement=snap.tri_displacement)
    grains = Grains(grain_id=net.grain_ids.astype(np.int64), volume=snap.grain_volume,
                    volume_rate=snap.grain_rate, quat=np.full((len(net.grain_ids), 4), np.nan))
    notes = dict(source="ggm.motion.fronttrack", network=net.name, steps=snap.steps,
                 laws=[l.describe() for l in net.laws], face_swept_mm3=snap.face_swept.tolist(),
                 meta=net.meta, **snap.info)
    fine = FineLabels()
    if fine_spacing is not None:
        lab, sp, org, info = rasterize(snap.X, net.tris, net.tri_face, net.pairs, net.lo,
                                       net.hi, fine_spacing)
        fine = FineLabels(labels=lab, spacing=sp, origin=org)
        notes["fine"] = info
    sid = state_id or f"{net.name}_s{snap.index}"
    return GroundTruthState(
        state_id=sid, time=float(snap.time), faces=faces, grains=grains, mesh=mesh,
        junctions=junctions(net, snap), fine=fine, time_unit=time_unit,
        prev_state=prev_id if snap.index > 0 else None, dt=snap.dt,
        domain={"lo": net.lo.tolist(), "hi": net.hi.tolist()},
        notes=json.dumps(notes, default=float))


def write_run(net: Network, snaps: list[Snapshot], out_dir, **kw) -> list[GroundTruthState]:
    """Write every snapshot as `<out_dir>/<name>_s<k>.{npz,json}`; returns the states."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    states, prev = [], None
    for s in snaps:
        st = to_state(net, s, prev_id=prev, **kw)
        save_state(st, out / st.state_id)
        states.append(st)
        prev = st.state_id
    return states
