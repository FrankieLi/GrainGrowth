"""T3b: the frozen pipeline (M1c, D6) on T3a states (PLAN T3b, D-20261130-N146 to N148).

The frozen M1c and D6 scripts read T2 states by T2 names and build their virtual experiments
with periodic random sub-voxel placements. T3a states differ in three ways, handled here and
nowhere else:

- names and frame: `t3a_<tag>_s<k>` with fine labels at 2 um in the sample frame;
- label 0 is the exterior (outside the cylinder and the scan ends). It is never a grain: every
  estimator already treats label 0 as "no data" (D1, D3 and the voxel faces count only pairs of
  two labels > 0; the mesher's label-0 triangles are wall triangles, dropped by
  `recon_r2.split_faces` and flagged `wall` by `m1.geom.grain_integrals`). The D6 voxel arm's
  wall flag only looks at the volume's outer layer, so grains touching label 0 are flagged here
  (`exterior_grains`);
- placements: centre sampling at h = 4 um on the measured grid (T3a `measured_volume`, the tie
  at a fine-voxel corner to the upper voxel) offset by whole fine voxels. With h = 2 dx a
  sub-voxel shift can only select one of 2^3 lattices of fine-voxel centres, so a placement is
  a parity vector (pz, py, px) in {0, 1}^3 and (0, 0, 0) is T3a's own `vexp`.

C has no property model (equal M and gamma). Its faces are classed with A's labels: the T2
property model applied to the grain orientations, which are A's (C keeps the measured
orientations), so `load_t3_state(..., model=...)` fills `property_model` and `faces.cls`.
"""
from __future__ import annotations

import json
from functools import wraps
from pathlib import Path

import numpy as np
from scipy import ndimage

from .. import recon_r1 as R
from .. import recon_r2 as Q
from ..groundtruth import load_state
from ..properties import PropertyModel
from ..vexp import MeasuredVolume, VirtualExperiment


def state_path(states_dir, prefix: str, k: int) -> Path:
    """`<states_dir>/<prefix>_s<k>` (prefix t3a_A, t3a_B, t3a_C, or a throwaway's)."""
    return Path(states_dir) / f"{prefix}_s{k}"


def load_t3_state(path, model: dict | None = None, reclass: bool = False):
    """A T3a state. With `model` (a PropertyModel dict) and no property model in the state (C),
    or with `reclass`, the model is attached and `faces.cls` recomputed from the grain
    orientations."""
    st = load_state(path)
    if model is not None and (st.property_model is None or reclass):
        st.property_model = model
        pm = PropertyModel.from_dict(model)
        f = st.faces
        if len(f.pair):
            lut = {int(g): q for g, q in zip(st.grains.grain_id, st.grains.quat)}
            q1 = np.array([lut[int(a)] for a in f.pair[:, 0]])
            q2 = np.array([lut[int(b)] for b in f.pair[:, 1]])
            f.cls = np.asarray(pm.classify(q1, q2), np.int64)
    return st


def valid_fraction(st) -> np.ndarray:
    return np.array(json.loads(st.notes)["face_curvature_valid_fraction"], float)


def placement_volume(state, parity, h: float = 0.004) -> MeasuredVolume:
    """Centre sampling at spacing h on the measured grid (voxel centres lo + h/2 + k h) moved by
    `parity` fine voxels per axis; the sampling point moved by 1e-6 h along +z, +y, +x as T3a's
    `measured_volume` (parity (0, 0, 0) reproduces it). Points outside the fine box read 0."""
    lo, hi = np.asarray(state.domain["lo"]), np.asarray(state.domain["hi"])
    dx = np.asarray(state.fine.spacing, float)
    ve = VirtualExperiment.covering(lo, hi, h, sampling="centre")
    org0 = np.asarray(ve.origin) + np.asarray(parity, float) * dx
    ve = VirtualExperiment(spacing=ve.spacing, origin=tuple(org0 + 1e-6 * h), shape=ve.shape,
                           sampling="centre")
    lab = state.fine.labels
    sp, org = np.asarray(state.fine.spacing, float), np.asarray(state.fine.origin, float)
    out = np.zeros(ve.shape, np.int32)
    o = np.asarray(ve.origin)
    s = np.asarray(ve.spacing)
    axes = [np.rint((o[a] + s[a] * np.arange(ve.shape[a]) - org[a]) / sp[a]).astype(np.int64)
            for a in range(3)]
    ok = [(ix >= 0) & (ix < lab.shape[a]) for a, ix in enumerate(axes)]
    sub = lab[np.ix_(axes[0][ok[0]], axes[1][ok[1]], axes[2][ok[2]])]
    out[np.ix_(np.flatnonzero(ok[0]), np.flatnonzero(ok[1]), np.flatnonzero(ok[2]))] = sub
    conf = np.where(out > 0, 1.0, 0.0).astype(np.float32)
    meta = dict(state_id=state.state_id, time=float(state.time), parity=list(map(int, parity)),
                sampling="centre", tie_break="sampling point moved by 1e-6 h along +z, +y, +x")
    return MeasuredVolume(labels=out, spacing=s, origin=org0, conf=conf, quat=None, meta=meta)


def exterior_grains(lab: np.ndarray) -> set:
    """Labels > 0 that touch label 0 (6-neighbours) or the volume's outer layer."""
    ext = ndimage.binary_dilation(lab == 0, structure=ndimage.generate_binary_structure(3, 1))
    s = set(np.unique(lab[ext & (lab > 0)]).tolist())
    for ax in range(3):
        for idx in (0, -1):
            s |= set(np.unique(np.take(lab, idx, axis=ax)).tolist())
    s.discard(0)
    return s


_MESH_R2 = Q.mesh_r2


def set_mesher_timeout(seconds: int, log: str | Path | None = None):
    """Make `recon_r2.mesh_r2` (used by the M1c and D6 measurements) pass `timeout` to the
    mesher. Everything else of the call is unchanged. With `log`, one JSON line per call
    (labels, mesher seconds, triangles) is appended to that file."""
    @wraps(_MESH_R2)
    def mesh_r2(vol, *, init: str = "centroid", seed: int = 0):
        hmax = float(np.max(vol.spacing))
        args = R.with_init(R.prod_args(scale=hmax / 0.004), init)
        S = R.mesh_volume(vol, args=args, seed=seed, centroid_fallback=False,
                          timeout=int(seconds))
        if log is not None:
            with open(log, "a") as fh:
                fh.write(json.dumps(dict(state=vol.meta.get("state_id"), seed=seed,
                                         timeout_s=int(seconds), **S.stats)) + "\n")
        return S
    Q.mesh_r2 = mesh_r2
    return mesh_r2
