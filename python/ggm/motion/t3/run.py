"""Driver of a T3a run: the T2 run (`ggm.motion.t2.run.Run`) on the Anneal0 start with a
fixed exterior, states written in the sample frame (the measured file's coordinates, mm), and
the virtual experiment at h = 4 um on the measured grid.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from ..groundtruth import save_state
from ..t2.run import Run
from ..vexp import MeasuredVolume, VirtualExperiment


class T3Run(Run):
    """Run whose states carry the sample-frame origin and domain of the fine grid and the
    T3a provenance in their notes."""

    def __init__(self, cfg, labels, tables, quats, origin, info: dict | None = None):
        g1 = int(labels.max()) + 1             # the simulator takes G from the labels
        tables = {k: (v[:g1, :g1] if isinstance(v, np.ndarray) and v.ndim == 2 else v)
                  for k, v in tables.items()}
        super().__init__(cfg, labels=labels, tables=tables, quats=quats[:g1])
        self.origin = np.asarray(origin, float)            # centre of fine voxel (0, 0, 0)
        self.info = info or {}

    def _finish(self, p, out_dir=None):
        summ, st = super()._finish(p, None)
        dx = self.sim.dx
        lo = self.origin - dx / 2
        st.domain = {"lo": lo.tolist(), "hi": (lo + dx * np.array(self.sim.shape)).tolist()}
        if st.fine.present:
            st.fine.origin = self.origin.copy()
        notes = json.loads(st.notes)
        notes.update(source="ggm.motion.t3", periodic=False,
                     exterior="label 0 in fine/labels: fixed, neutral wetting", t3a=self.info)
        st.notes = json.dumps(notes, default=float)
        if out_dir is not None:
            save_state(st, Path(out_dir) / st.state_id)
        return summ, st


def measured_volume(state, h: float) -> MeasuredVolume:
    """Centre-point sampling at spacing h on the grid whose voxel centres are lo + h/2 + k h
    (the measured file's grid when lo was aligned to it). With an even fine-to-h ratio the
    centre point falls on a fine-voxel corner; the sampling point is moved by 1e-6 h along +z,
    +y, +x so the tie always goes to the upper voxel (otherwise round-off decides it).
    conf = 0 where the label is 0 (exterior), as in the measured format."""
    lo, hi = np.asarray(state.domain["lo"]), np.asarray(state.domain["hi"])
    ve = VirtualExperiment.covering(lo, hi, h, sampling="centre")
    org = np.asarray(ve.origin) + 1e-6 * h
    ve = VirtualExperiment(spacing=ve.spacing, origin=tuple(org), shape=ve.shape,
                           sampling="centre")
    mv = ve.run(state)
    mv.origin = np.asarray(org) - 1e-6 * h
    mv.conf = np.where(mv.labels > 0, 1.0, 0.0).astype(np.float32)
    mv.meta["tie_break"] = "sampling point moved by 1e-6 h along +z, +y, +x"
    return mv
