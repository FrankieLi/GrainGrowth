"""Fidelity of a grain mesh to the measured microstructure.

Definitions (also in docs/autoresearch/PLAN.md, "The fidelity metric"):

* Reference: the segmented 4 um label volume built from all measured layers.
* Boundary band: in-sample reference voxels within `band` (mm) of a voxel face shared by
  two different grains. Interior voxels are almost always right, so they are left out.
* BBA (boundary-band accuracy): share of boundary-band voxel centres, on the evaluation
  layers, whose grain in the mesh (the tetrahedron that contains the point) equals the
  reference grain. For a held-out build the evaluation layers are the layers the mesher
  did not see, so BBA measures how well the mesh predicts boundaries between layers.
* Boundary distance: two-sided distance between mesh grain-boundary triangles (centroids)
  and reference boundary points (centres of voxel faces between two grains), matched by
  grain pair. Reported as mean and 95th percentile, in um.
* Topology: grains present in the mesh, grain-adjacency Jaccard index (pairs that touch
  in the reference vs pairs that share a mesh facet), grains split into pieces.
* Staircase index: area share of grain-boundary triangles whose normal lies within 5 deg
  of a voxel axis. A smooth, randomly oriented surface gives about 0.011.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy import ndimage
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

from .voxelize import Volume
from .xmesh import XMesh, locate_labels


def _face_pairs(lab: np.ndarray):
    """Yield (axis, mask of faces between voxel i and i+1 along axis with different grains)."""
    for ax in range(3):
        a = np.take(lab, range(0, lab.shape[ax] - 1), axis=ax)
        b = np.take(lab, range(1, lab.shape[ax]), axis=ax)
        yield ax, a, b, (a != b) & (a > 0) & (b > 0)


def reference_boundary(lab: np.ndarray, origin, spacing):
    """Boundary points (xyz, mm) at voxel-face centres between two grains, and their pairs."""
    pts, pairs = [], []
    for ax, a, b, m in _face_pairs(lab):
        idx = np.argwhere(m).astype(float)
        idx[:, ax] += 0.5
        zyx = np.asarray(origin) + idx * np.asarray(spacing)
        pts.append(zyx[:, ::-1])
        pairs.append(np.sort(np.stack([a[m], b[m]], 1), 1))
    return np.concatenate(pts), np.concatenate(pairs)


def boundary_band(lab: np.ndarray, spacing, band: float) -> np.ndarray:
    bnd = np.zeros(lab.shape, bool)
    for ax, a, b, m in _face_pairs(lab):
        sl_a = [slice(None)] * 3
        sl_b = [slice(None)] * 3
        sl_a[ax] = slice(0, -1)
        sl_b[ax] = slice(1, None)
        bnd[tuple(sl_a)] |= m
        bnd[tuple(sl_b)] |= m
    d = ndimage.distance_transform_edt(~bnd, sampling=spacing)
    return (d <= band) & (lab > 0)


def _pair_nn(p_from, k_from, p_to, k_to):
    """Distance from each p_from to the nearest p_to with the same pair key (inf if none)."""
    keys = np.unique(np.concatenate([k_from, k_to]))
    dense = {k: i for i, k in enumerate(keys)}
    big = 10.0  # mm, far larger than the sample
    kf = np.array([dense[k] for k in k_from]) * big
    kt = np.array([dense[k] for k in k_to]) * big
    tree = cKDTree(np.column_stack([p_to, kt]))
    d, i = tree.query(np.column_stack([p_from, kf]), k=1)
    same = k_to[i] == k_from
    return np.where(same, d, np.inf)


def evaluate(mesh: XMesh, ref: Volume, crop=None, eval_layers=None, band: float = 0.004,
             margin: int = 1, seen_layers=None) -> dict:
    """Score `mesh` (labels already mapped to the reference's labels) against `ref`.

    crop: (z0, z1, y0, y1, x0, x1) voxel box of the reference the mesh covers.
    eval_layers: absolute reference z indices to score BBA on (None = all in crop).
    """
    lab = ref.labels
    sp = np.array(ref.spacing, float)
    org = np.array(ref.origin, float)
    if crop is None:
        crop = (0, lab.shape[0], 0, lab.shape[1], 0, lab.shape[2])
    z0, z1, y0, y1, x0, x1 = crop
    sub = lab[z0:z1, y0:y1, x0:x1]
    sorg = org + sp * np.array([z0, y0, x0])
    res: dict = {}

    # --- BBA on evaluation layers (margin voxels in from the crop sides) ---
    bandm = boundary_band(sub, sp, band)
    inner = np.zeros_like(bandm)
    inner[margin:sub.shape[0] - margin, margin:sub.shape[1] - margin, margin:sub.shape[2] - margin] = True
    layers = range(z0, z1) if eval_layers is None else [z for z in eval_layers if z0 <= z < z1]
    zsel = np.zeros(sub.shape[0], bool)
    zsel[[z - z0 for z in layers]] = True
    inner &= zsel[:, None, None]
    for name, m in (("bba", bandm & inner), ("acc_all", (sub > 0) & inner)):
        idx = np.argwhere(m)
        xyz = (sorg + idx * sp)[:, ::-1]
        got = locate_labels(mesh, xyz)
        want = sub[m]
        res[name] = float((got == want).mean()) if len(want) else float("nan")
        res[f"n_{name}"] = int(len(want))
        if name == "bba":
            res["bba_outside_mesh"] = float((got == 0).mean()) if len(want) else float("nan")

    # --- boundary distance, matched by grain pair ---
    rp, rpair = reference_boundary(sub, sorg, sp)
    inside_xy = ((rp[:, 0] > sorg[2] + margin * sp[2]) & (rp[:, 0] < sorg[2] + (sub.shape[2] - 1 - margin) * sp[2])
                 & (rp[:, 1] > sorg[1] + margin * sp[1]) & (rp[:, 1] < sorg[1] + (sub.shape[1] - 1 - margin) * sp[1]))
    rp, rpair = rp[inside_xy], rpair[inside_xy]
    gb = (mesh.tri_labels[:, 0] > 0) & (mesh.tri_labels[:, 1] > 0)
    T = mesh.verts[mesh.tris[gb]]
    mc = T.mean(1)
    mpair = mesh.tri_labels[gb]
    n = np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0])
    area = 0.5 * np.linalg.norm(n, axis=1)
    keep = ((mc[:, 0] > rp[:, 0].min()) & (mc[:, 0] < rp[:, 0].max())
            & (mc[:, 1] > rp[:, 1].min()) & (mc[:, 1] < rp[:, 1].max()))
    mc, mpair, area, n = mc[keep], mpair[keep], area[keep], n[keep]
    rk = rpair[:, 0].astype(np.int64) * 1_000_000 + rpair[:, 1]
    mk = mpair[:, 0].astype(np.int64) * 1_000_000 + mpair[:, 1]
    d_mr = _pair_nn(mc, mk, rp, rk)
    d_rm = _pair_nn(rp, rk, mc, mk)
    fm, fr = np.isfinite(d_mr), np.isfinite(d_rm)
    um = 1000.0
    res["bdist_mesh_to_ref_mean_um"] = float(np.average(d_mr[fm], weights=area[fm]) * um) if fm.any() else float("nan")
    res["bdist_mesh_to_ref_p95_um"] = float(np.percentile(d_mr[fm], 95) * um) if fm.any() else float("nan")
    res["bdist_ref_to_mesh_mean_um"] = float(d_rm[fr].mean() * um) if fr.any() else float("nan")
    res["bdist_ref_to_mesh_p95_um"] = float(np.percentile(d_rm[fr], 95) * um) if fr.any() else float("nan")
    res["bdist_sym_mean_um"] = 0.5 * (res["bdist_mesh_to_ref_mean_um"] + res["bdist_ref_to_mesh_mean_um"])

    # --- topology ---
    ref_grains = set(np.unique(sub[sub > 0]).tolist())
    mesh_grains = set(np.unique(mesh.tet_label[mesh.tet_label > 0]).tolist())
    res["grains_ref"] = len(ref_grains)
    res["grains_missing"] = len(ref_grains - mesh_grains)
    if seen_layers is not None:
        zs = [z - z0 for z in seen_layers if z0 <= z < z1]
        seen = set(np.unique(sub[zs][sub[zs] > 0]).tolist())
        res["grains_missing_seen"] = len(seen - mesh_grains)   # grains the mesher could see

    rpairs = set(map(tuple, np.unique(rpair, axis=0).tolist())) if len(rpair) else set()
    allm = mesh.tri_labels[(mesh.tri_labels[:, 0] > 0)]
    mpairs = set(map(tuple, np.unique(allm, axis=0).tolist())) if len(allm) else set()
    # reference pairs over the whole crop (not only the inner part) for a fair comparison
    _, rpair_all = reference_boundary(sub, sorg, sp)
    rpairs_all = set(map(tuple, np.unique(rpair_all, axis=0).tolist())) if len(rpair_all) else set()
    inter = len(rpairs_all & mpairs)
    union = len(rpairs_all | mpairs)
    res["adjacency_jaccard"] = inter / union if union else float("nan")
    res["pairs_ref"] = len(rpairs_all)
    res["pairs_mesh"] = len(mpairs)
    res["grains_split"] = _split_grains(mesh, sub)

    # --- staircase index ---
    if len(n):
        nn = n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-30)
        axis = np.abs(nn).max(1) >= np.cos(np.radians(5))
        res["staircase_index"] = float(area[axis].sum() / area.sum())
        res["gb_area_mm2"] = float(area.sum())
    return res


def _split_grains(mesh: XMesh, sub: np.ndarray) -> int:
    """Grains whose mesh tets form more pieces (face-connected) than the reference voxels."""
    t = np.sort(mesh.tets, 1)
    faces = np.concatenate([t[:, [1, 2, 3]], t[:, [0, 2, 3]], t[:, [0, 1, 3]], t[:, [0, 1, 2]]])
    owner = np.tile(np.arange(len(t)), 4)
    order = np.lexsort(faces.T[::-1])
    f, o = faces[order], owner[order]
    same = np.all(f[1:] == f[:-1], 1)
    a, b = o[:-1][same], o[1:][same]
    keep = mesh.tet_label[a] == mesh.tet_label[b]
    a, b = a[keep], b[keep]
    g = coo_matrix((np.ones(len(a)), (a, b)), shape=(len(t), len(t)))
    _, comp = connected_components(g, directed=False)
    mesh_pieces = {}
    for lab_, c in zip(mesh.tet_label, comp):
        mesh_pieces.setdefault(lab_, set()).add(c)
    ref_comp, _ = ndimage.label(sub > 0)
    split = 0
    for lab_, cs in mesh_pieces.items():
        if lab_ == 0:
            continue
        _, nref = ndimage.label(sub == lab_)
        if len(cs) > max(nref, 1):
            split += 1
    return split


def load_mesh_for_eval(xmesh_path: str | Path, labelmap_path: str | Path) -> XMesh:
    from .xmesh import read_xmesh
    return read_xmesh(xmesh_path).relabel(np.load(labelmap_path))


def save_json(d: dict, path: str | Path) -> None:
    Path(path).write_text(json.dumps(d, indent=2, sort_keys=True))


def copy_layer_baseline(ref: Volume, crop, eval_layers, band: float = 0.004, margin: int = 1) -> dict:
    """BBA of the no-mesh guess: a held-out layer copied from the seen layer below (or above).

    Any mesh built from the seen layers should beat this to be worth its cost.
    """
    lab = ref.labels
    z0, z1, y0, y1, x0, x1 = crop
    sub = lab[z0:z1, y0:y1, x0:x1]
    sp = np.array(ref.spacing, float)
    bandm = boundary_band(sub, sp, band)
    out = {}
    for name, dz in (("below", -1), ("above", 1)):
        ok = n = 0
        for z in eval_layers:
            k = z - z0
            if not (margin <= k < sub.shape[0] - margin) or not (0 <= k + dz < sub.shape[0]):
                continue
            m = bandm[k, margin:-margin, margin:-margin]
            got = sub[k + dz, margin:-margin, margin:-margin][m]
            want = sub[k, margin:-margin, margin:-margin][m]
            ok += int((got == want).sum())
            n += int(m.sum())
        out[f"bba_copy_{name}"] = ok / n if n else float("nan")
    return out
