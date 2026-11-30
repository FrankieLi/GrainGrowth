"""Virtual experiment: groundtruth state -> measured label volume, like data/anneal0_4um.npz.

Steps, in order: rigid motion of the sample, per-layer in-plane shifts, sampling on the
measurement grid (centre point or majority of k^3 sub-points), label noise near boundaries,
missing voxels. Every random choice comes from one seeded generator.

Output layout matches ggm.voxelize.Volume: labels (nz, ny, nx) int32 with 0 = no data,
spacing (3,), origin (3,) = centre of voxel (0, 0, 0), conf (nz, ny, nx), optional quat,
plus `meta_json` (the settings).
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Callable

import numpy as np
from scipy.spatial.transform import Rotation

from .analytic import label_fn
from .groundtruth import GroundTruthState


@dataclass
class MeasuredVolume:
    labels: np.ndarray
    spacing: np.ndarray
    origin: np.ndarray
    conf: np.ndarray
    quat: np.ndarray | None = None
    meta: dict = field(default_factory=dict)

    def save(self, path: str | Path) -> Path:
        d = dict(labels=self.labels.astype(np.int32), spacing=np.asarray(self.spacing, float),
                 origin=np.asarray(self.origin, float), conf=self.conf.astype(np.float32),
                 meta_json=np.array(json.dumps(self.meta)))
        if self.quat is not None:
            d["quat"] = self.quat.astype(np.float32)
        p = Path(path).with_suffix(".npz")
        np.savez_compressed(p, **d)
        return p

    @staticmethod
    def load(path: str | Path) -> "MeasuredVolume":
        z = np.load(path)
        return MeasuredVolume(labels=z["labels"], spacing=z["spacing"], origin=z["origin"],
                              conf=z["conf"] if "conf" in z else np.ones(z["labels"].shape, np.float32),
                              quat=z["quat"] if "quat" in z else None,
                              meta=json.loads(str(z["meta_json"])) if "meta_json" in z else {})

    def centres(self, axis: int) -> np.ndarray:
        return self.origin[axis] + self.spacing[axis] * np.arange(self.labels.shape[axis])


@dataclass
class VirtualExperiment:
    spacing: tuple                       # (dz, dy, dx) mm
    origin: tuple                        # centre of voxel (0,0,0), mm
    shape: tuple                         # (nz, ny, nx)
    sampling: str = "centre"             # "centre" | "majority"
    supersample: int = 4                 # k for majority (k^3 sub-points per voxel)
    label_noise: float = 0.0             # probability per boundary voxel of taking a neighbour's label
    layer_shift_vox: float = 0.0         # std of per-layer in-plane (y, x) shift, in voxels
    rigid_rotvec_deg: tuple = (0.0, 0.0, 0.0)   # rotation vector (z, y, x axes), degrees
    rigid_shift: tuple = (0.0, 0.0, 0.0)        # translation, mm
    rigid_center: tuple | None = None           # rotation centre; default grid centre
    missing_fraction: float = 0.0        # fraction of voxels dropped (label 0, conf 0)
    missing_band_only: bool = True       # drop only boundary voxels (low confidence there)
    seed: int = 0

    @staticmethod
    def covering(lo, hi, h, **kw) -> "VirtualExperiment":
        """Grid of spacing h (scalar or (dz, dy, dx)) whose voxels tile the box [lo, hi]."""
        lo, hi = np.asarray(lo, float), np.asarray(hi, float)
        h = np.broadcast_to(np.asarray(h, float), (3,))
        shape = np.maximum(1, np.round((hi - lo) / h).astype(int))
        return VirtualExperiment(spacing=tuple(h), origin=tuple(lo + h / 2),
                                 shape=tuple(int(s) for s in shape), **kw)

    # ---------------------------------------------------------------- label sources
    @staticmethod
    def source(state: GroundTruthState) -> Callable[[np.ndarray], np.ndarray]:
        if state.analytic is not None:
            return label_fn(state.analytic)
        if state.fine.present:
            lab, sp, org = state.fine.labels, np.asarray(state.fine.spacing), np.asarray(state.fine.origin)

            def f(p):
                idx = np.rint((p - org) / sp).astype(np.int64)
                ok = np.all((idx >= 0) & (idx < lab.shape), axis=-1)
                out = np.zeros(len(p), np.int32)
                i = idx[ok]
                out[ok] = lab[i[:, 0], i[:, 1], i[:, 2]]
                return out
            return f
        raise ValueError("state has neither an analytic spec nor fine labels")

    # ---------------------------------------------------------------- main
    def run(self, state: GroundTruthState) -> MeasuredVolume:
        rng = np.random.default_rng(self.seed)
        f = self.source(state)
        sp = np.asarray(self.spacing, float)
        org = np.asarray(self.origin, float)
        nz, ny, nx = self.shape
        center = (np.asarray(self.rigid_center, float) if self.rigid_center is not None
                  else org + sp * (np.asarray(self.shape) - 1) / 2)
        rot = Rotation.from_rotvec(np.radians(self.rigid_rotvec_deg))
        rinv = rot.inv().as_matrix()
        tshift = np.asarray(self.rigid_shift, float)
        shifts = (rng.normal(0, self.layer_shift_vox, (nz, 2)) * sp[1:]
                  if self.layer_shift_vox > 0 else np.zeros((nz, 2)))
        if self.sampling == "centre":
            offs = np.zeros((1, 3))
        elif self.sampling == "majority":
            k = self.supersample
            u = (np.arange(k) + 0.5) / k - 0.5
            offs = np.stack(np.meshgrid(u, u, u, indexing="ij"), -1).reshape(-1, 3) * sp
        else:
            raise ValueError(self.sampling)
        yy, xx = np.meshgrid(org[1] + sp[1] * np.arange(ny), org[2] + sp[2] * np.arange(nx),
                             indexing="ij")
        labels = np.zeros(self.shape, np.int32)
        for iz in range(nz):
            base = np.stack([np.full(yy.shape, org[0] + sp[0] * iz),
                             yy + shifts[iz, 0], xx + shifts[iz, 1]], -1).reshape(-1, 1, 3)
            pts = (base + offs[None]).reshape(-1, 3)
            # measured point x_m sees the sample point R^-1 (x_m - c - t) + c
            pts = (pts - center - tshift) @ rinv.T + center
            lab = f(pts).reshape(-1, len(offs))
            labels[iz] = _mode_rows(lab).reshape(ny, nx)
        conf = np.ones(self.shape, np.float32)
        band = boundary_band(labels)
        if self.label_noise > 0:
            labels = _label_noise(labels, band, self.label_noise, rng)
        if self.missing_fraction > 0:
            pool = np.flatnonzero(band) if self.missing_band_only else np.arange(labels.size)
            drop = rng.choice(pool, size=int(round(self.missing_fraction * len(pool))),
                              replace=False)
            labels.flat[drop] = 0
            conf.flat[drop] = 0
        quat = None
        if len(state.grains.grain_id) and np.isfinite(state.grains.quat).all():
            lut = {int(g): q for g, q in zip(state.grains.grain_id, state.grains.quat)}
            quat = np.zeros((*self.shape, 4), np.float32)
            for g, q in lut.items():
                quat[labels == g] = q
        meta = asdict(self)
        meta.update(state_id=state.state_id, time=state.time,
                    layer_shifts_mm=shifts.tolist() if self.layer_shift_vox > 0 else None)
        return MeasuredVolume(labels=labels, spacing=sp, origin=org, conf=conf, quat=quat,
                              meta=meta)


def _mode_rows(lab: np.ndarray) -> np.ndarray:
    """Most frequent value per row; ties go to the smallest label."""
    if lab.shape[1] == 1:
        return lab[:, 0]
    s = np.sort(lab, axis=1)
    n, k = s.shape
    best = s[:, 0].copy()
    best_n = np.zeros(n, int)
    run = np.ones(n, int)
    for c in range(1, k + 1):
        if c < k:
            same = s[:, c] == s[:, c - 1]
        else:
            same = np.zeros(n, bool)
        end = ~same
        better = end & (run > best_n)
        best[better] = s[better, c - 1]
        best_n[better] = run[better]
        run = np.where(same, run + 1, 1)
    return best


def boundary_band(labels: np.ndarray) -> np.ndarray:
    """Voxels with a 6-neighbour of a different (nonzero) label."""
    band = np.zeros(labels.shape, bool)
    for ax in range(labels.ndim):
        a = np.moveaxis(labels, ax, 0)
        b = np.moveaxis(band, ax, 0)
        diff = (a[1:] != a[:-1]) & (a[1:] > 0) & (a[:-1] > 0)
        b[1:] |= diff
        b[:-1] |= diff
    return band


def _label_noise(labels, band, p, rng):
    out = labels.copy()
    cand = np.flatnonzero(band & (rng.random(labels.shape) < p))
    if not len(cand):
        return out
    idx = np.array(np.unravel_index(cand, labels.shape)).T
    steps = np.array([[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1]])
    order = rng.permuted(np.tile(np.arange(6), (len(cand), 1)), axis=1)
    done = np.zeros(len(cand), bool)
    for c in range(6):
        nb = idx + steps[order[:, c]]
        ok = ~done & np.all((nb >= 0) & (nb < labels.shape), axis=1)
        nl = np.zeros(len(cand), labels.dtype)
        nl[ok] = labels[nb[ok, 0], nb[ok, 1], nb[ok, 2]]
        take = ok & (nl > 0) & (nl != labels.flat[cand])
        out.flat[cand[take]] = nl[take]
        done |= take
    return out
