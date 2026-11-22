"""Turn a stack of .mic layers into a 3D grain-label image.

Follows the settings of Frankie's Ni pipeline (MicAnalyzer/Src/main.Ni.mesh.cpp):
layer spacing 4 um, in-plane pixel 4 um, grains = connected regions whose
neighbour-to-neighbour misorientation is below 0.5 deg (cubic symmetry),
then majority filters to clean single-voxel noise.

Label convention for the output: 0 = outside the sample / no data, 1..G = grains.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from scipy import ndimage
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

from .mic import MicLayer, layer_files, read_mic
from .orient import euler_to_quat, misorientation_deg


@dataclass
class Volume:
    labels: np.ndarray            # (nz, ny, nx) int32, 0 = outside
    spacing: tuple                # (dz, dy, dx) in mm
    origin: tuple                 # (z0, y0, x0) of voxel (0,0,0) centre, mm
    quat: np.ndarray | None = None  # (nz, ny, nx, 4) per-voxel orientation (optional)
    conf: np.ndarray | None = None
    meta: dict = field(default_factory=dict)

    def save(self, path: str | Path, with_orient: bool = False) -> None:
        d = dict(labels=self.labels, spacing=np.array(self.spacing),
                 origin=np.array(self.origin))
        if with_orient and self.quat is not None:
            d["quat"] = self.quat.astype(np.float32)
            d["conf"] = self.conf.astype(np.float32)
        np.savez_compressed(path, **d)

    @staticmethod
    def load(path: str | Path) -> "Volume":
        z = np.load(path)
        return Volume(labels=z["labels"], spacing=tuple(z["spacing"]),
                      origin=tuple(z["origin"]),
                      quat=z["quat"] if "quat" in z else None,
                      conf=z["conf"] if "conf" in z else None)


def rasterize_layer(layer: MicLayer, xs: np.ndarray, ys: np.ndarray, min_conf: float
                    ) -> tuple[np.ndarray, np.ndarray]:
    """Sample a layer at pixel centres. Returns (index into layer or -1, conf) on (ny, nx)."""
    keep = layer.conf >= min_conf
    idx_keep = np.nonzero(keep)[0]
    verts = layer.vertices()[keep]
    cent = verts.mean(1)
    tree = cKDTree(cent)
    X, Y = np.meshgrid(xs, ys)
    P = np.stack([X.ravel(), Y.ravel()], 1)
    k = 6
    _, cand = tree.query(P, k=k)
    out = np.full(len(P), -1, dtype=np.int64)
    for j in range(k):
        c = cand[:, j]
        valid = (c < len(cent)) & (out < 0)
        if not valid.any():
            continue
        v = verts[c[valid]]
        inside = _in_triangle(P[valid], v)
        sel = np.nonzero(valid)[0][inside]
        out[sel] = c[valid][inside]
    res = np.where(out >= 0, idx_keep[np.clip(out, 0, None)], -1)
    return res.reshape(len(ys), len(xs)), None


def _in_triangle(p: np.ndarray, v: np.ndarray, eps: float = 1e-9) -> np.ndarray:
    a, b, c = v[:, 0], v[:, 1], v[:, 2]
    def cross(o, u, w):
        return (u[:, 0] - o[:, 0]) * (w[:, 1] - o[:, 1]) - (u[:, 1] - o[:, 1]) * (w[:, 0] - o[:, 0])
    d1, d2, d3 = cross(p, a, b), cross(p, b, c), cross(p, c, a)
    neg = (d1 < -eps) | (d2 < -eps) | (d3 < -eps)
    pos = (d1 > eps) | (d2 > eps) | (d3 > eps)
    return ~(neg & pos)


def build_orientation_volume(folder: str | Path, dz: float = 0.004, pixel: float = 0.004,
                             min_conf: float = 0.0, layers: list[int] | None = None,
                             xy_bounds: tuple | None = None, verbose: bool = True) -> Volume:
    files = layer_files(folder)
    if layers is not None:
        files = [(i, p) for i, p in files if i in set(layers)]
    mics = [(i, read_mic(p)) for i, p in files]
    if xy_bounds is None:
        allv = np.concatenate([m.vertices().reshape(-1, 2) for _, m in mics])
        lo, hi = allv.min(0), allv.max(0)
    else:
        lo, hi = np.array(xy_bounds[:2]), np.array(xy_bounds[2:])
    xs = np.arange(lo[0] + pixel / 2, hi[0], pixel)
    ys = np.arange(lo[1] + pixel / 2, hi[1], pixel)
    nz, ny, nx = len(mics), len(ys), len(xs)
    quat = np.zeros((nz, ny, nx, 4), np.float32)
    conf = np.full((nz, ny, nx), -1.0, np.float32)
    for kz, (i, m) in enumerate(mics):
        idx, _ = rasterize_layer(m, xs, ys, min_conf)
        ok = idx >= 0
        q = euler_to_quat(m.euler)
        quat[kz][ok] = q[idx[ok]]
        conf[kz][ok] = m.conf[idx[ok]]
        if verbose:
            print(f"layer z{i}: {m.xy.shape[0]} triangles, {ok.mean():.1%} pixels filled", flush=True)
    z0 = (mics[0][0] - 1) * dz
    return Volume(labels=np.zeros((nz, ny, nx), np.int32), spacing=(dz, pixel, pixel),
                  origin=(z0, ys[0], xs[0]), quat=quat, conf=conf,
                  meta=dict(layers=[i for i, _ in mics]))


def segment(vol: Volume, max_mis_deg: float = 0.5, min_grain_voxels: int = 8,
            n_majority: int = 2, verbose: bool = True) -> Volume:
    """Label grains by 6-connected flood fill under a misorientation threshold."""
    data = vol.conf >= 0
    shape = data.shape
    N = data.size
    flat_q = vol.quat.reshape(-1, 4)
    rows, cols = [], []
    ids = np.arange(N).reshape(shape)
    for ax in range(3):
        a = [slice(None)] * 3
        b = [slice(None)] * 3
        a[ax] = slice(0, -1)
        b[ax] = slice(1, None)
        ia, ib = ids[tuple(a)].ravel(), ids[tuple(b)].ravel()
        both = data.ravel()[ia] & data.ravel()[ib]
        ia, ib = ia[both], ib[both]
        mis = np.empty(len(ia), np.float32)
        for s in range(0, len(ia), 2_000_000):
            mis[s:s + 2_000_000] = misorientation_deg(flat_q[ia[s:s + 2_000_000]].astype(float),
                                                      flat_q[ib[s:s + 2_000_000]].astype(float))
        ok = mis < max_mis_deg
        rows.append(ia[ok])
        cols.append(ib[ok])
    r, c = np.concatenate(rows), np.concatenate(cols)
    g = coo_matrix((np.ones(len(r), np.int8), (r, c)), shape=(N, N))
    ncomp, comp = connected_components(g, directed=False)
    comp = comp.reshape(shape)
    comp[~data] = -1
    # relabel by size, drop tiny components (become holes, filled below)
    u, counts = np.unique(comp[data], return_counts=True)
    big = u[counts >= min_grain_voxels]
    order = big[np.argsort(-counts[np.isin(u, big)])]
    remap = np.zeros(ncomp, np.int32)
    remap[order] = np.arange(1, len(order) + 1, dtype=np.int32)
    labels = np.where(data, remap[np.clip(comp, 0, None)], 0).astype(np.int32)
    if verbose:
        print(f"segment: {ncomp} components, {len(order)} grains >= {min_grain_voxels} voxels", flush=True)
    # fill holes inside the sample (data voxels in tiny grains) with nearest grain label
    sample = _per_slice_fill(data)
    holes = sample & (labels == 0)
    if holes.any():
        _, (iz, iy, ix) = ndimage.distance_transform_edt(labels == 0, return_indices=True)
        labels[holes] = labels[iz[holes], iy[holes], ix[holes]]
    for _ in range(n_majority):
        labels = majority_filter(labels, sample)
    vol.labels = labels
    return vol


def _per_slice_fill(data: np.ndarray) -> np.ndarray:
    out = np.zeros_like(data)
    for k in range(data.shape[0]):
        out[k] = ndimage.binary_fill_holes(ndimage.binary_closing(data[k], iterations=2))
    return out


def majority_filter(labels: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """3x3x3 majority vote among in-sample neighbours (ties keep the current label)."""
    shape = labels.shape
    pad = np.pad(labels, 1, constant_values=0)
    stack = np.stack([pad[1 + dz:1 + dz + shape[0], 1 + dy:1 + dy + shape[1], 1 + dx:1 + dx + shape[2]]
                      for dz in (-1, 0, 1) for dy in (-1, 0, 1) for dx in (-1, 0, 1)], 0)
    # mode along axis 0 ignoring zeros: sort and count runs
    s = np.sort(stack, 0)
    best = labels.copy()
    best_n = np.zeros(shape, np.int16)
    run = np.ones(shape, np.int16)
    for i in range(1, s.shape[0] + 1):
        if i < s.shape[0]:
            same = s[i] == s[i - 1]
        else:
            same = np.zeros(shape, bool)
        end = ~same
        val = s[i - 1]
        better = end & (val != 0) & (run > best_n)
        best = np.where(better, val, best)
        best_n = np.where(better, run, best_n)
        run = np.where(same, run + 1, 1)
    cur_n = (stack == labels[None]).sum(0)
    keep_cur = cur_n >= best_n
    out = np.where(keep_cur, labels, best)
    return np.where(mask, out, 0).astype(np.int32)
