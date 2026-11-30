"""Evaluator: score an estimator's output against groundtruth (plan metrics, step I0).

Input is a list of runs (one per simulation seed), each a pair (truth state, estimator
output). The truth state is the later state of an interval; its faces carry the mean normal
displacement since the earlier state, its mesh the fine boundary. Errors are area-weighted
(weights = truth face area, or truth triangle area for patches), with 95% bootstrap intervals
that resample runs, then faces within each run.

Output: one JSON-serialisable dict (written as one line with `write_results`) and per-face
rows for a CSV. Lengths reported in um, displacements per interval in um and in voxels.
"""
from __future__ import annotations

import csv
import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from .groundtruth import GroundTruthState

UM = 1000.0   # mm -> um


@dataclass
class EstimatorOutput:
    name: str
    face_pair: np.ndarray                                   # (N, 2); sign flips if (j, i)
    face_displacement: np.ndarray | None = None             # (N,) mm over the interval
    face_curvature: np.ndarray | None = None                # (N,) 1/mm, kappa = k1 + k2
    patch_points: np.ndarray | None = None                  # (P, 3) mm, where patches sit
    patch_pair: np.ndarray | None = None                    # (P, 2)
    patch_displacement: np.ndarray | None = None            # (P,) mm
    patch_curvature: np.ndarray | None = None               # (P,) 1/mm
    surface_points: np.ndarray | None = None                # (S, 3) mm, reconstructed boundary
    tl_grains: np.ndarray | None = None                     # (Nt, 3)
    tl_offsets: np.ndarray | None = None                    # (Nt + 1,)
    tl_points: np.ndarray | None = None                     # (P, 3) mm
    tl_velocity: np.ndarray | None = None                   # (P, 3) mm/time
    qp_grains: np.ndarray | None = None                     # (Nq, 4)
    qp_position: np.ndarray | None = None                   # (Nq, 3)
    qp_velocity: np.ndarray | None = None                   # (Nq, 3)
    class_M_gamma: dict | None = None                       # class name -> estimated M*gamma
    wall_s: float | None = None
    peak_gb: float | None = None
    meta: dict = field(default_factory=dict)


# ------------------------------------------------------------------------ geometry
def point_triangle_distance(p: np.ndarray, a: np.ndarray, b: np.ndarray, c: np.ndarray) -> np.ndarray:
    """Distance from points p (N,3) to triangles (a, b, c) (N,3 each); Ericson's regions."""
    ab, ac, ap = b - a, c - a, p - a
    d1, d2 = (ab * ap).sum(1), (ac * ap).sum(1)
    bp = p - b
    d3, d4 = (ab * bp).sum(1), (ac * bp).sum(1)
    cp = p - c
    d5, d6 = (ab * cp).sum(1), (ac * cp).sum(1)
    va = d3 * d6 - d5 * d4
    vb = d5 * d2 - d1 * d6
    vc = d1 * d4 - d3 * d2
    denom = va + vb + vc
    with np.errstate(divide="ignore", invalid="ignore"):
        v = vb / denom
        w = vc / denom
    q = a + ab * v[:, None] + ac * w[:, None]                         # interior
    def put(mask, val):
        q[mask] = val[mask]
    with np.errstate(divide="ignore", invalid="ignore"):
        # edges
        m = (vc <= 0) & (d1 >= 0) & (d3 <= 0)
        put(m, a + ab * (d1 / (d1 - d3))[:, None])
        m = (vb <= 0) & (d2 >= 0) & (d6 <= 0)
        put(m, a + ac * (d2 / (d2 - d6))[:, None])
        m = (va <= 0) & ((d4 - d3) >= 0) & ((d5 - d6) >= 0)
        put(m, b + (c - b) * ((d4 - d3) / ((d4 - d3) + (d5 - d6)))[:, None])
    # vertices
    put((d1 <= 0) & (d2 <= 0), a)
    put((d3 >= 0) & (d4 <= d3), b)
    put((d6 >= 0) & (d5 <= d6), c)
    return np.linalg.norm(p - q, axis=1)


def distance_to_mesh(points: np.ndarray, verts: np.ndarray, tris: np.ndarray, k: int = 16) -> np.ndarray:
    """Distance from points to a triangle mesh, exact over the k triangles nearest by centroid."""
    tv = verts[tris]
    tree = cKDTree(tv.mean(1))
    k = min(k, len(tris))
    _, cand = tree.query(points, k=k)
    cand = cand.reshape(len(points), k)
    best = np.full(len(points), np.inf)
    for j in range(k):
        t = tv[cand[:, j]]
        best = np.minimum(best, point_triangle_distance(points, t[:, 0], t[:, 1], t[:, 2]))
    return best


def point_polyline_distance(p: np.ndarray, line: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Distance from points to a polyline, and the index of the nearest line vertex."""
    if len(line) == 1:
        d = np.linalg.norm(p - line[0], axis=1)
        return d, np.zeros(len(p), int)
    a, b = line[:-1], line[1:]
    ab = b - a
    t = np.clip(((p[:, None] - a[None]) * ab[None]).sum(-1) / np.maximum((ab * ab).sum(-1), 1e-300), 0, 1)
    q = a[None] + t[..., None] * ab[None]
    d = np.linalg.norm(p[:, None] - q, axis=-1)
    seg = d.argmin(1)
    nearest_vertex = np.where(t[np.arange(len(p)), seg] < 0.5, seg, seg + 1)
    return d.min(1), nearest_vertex


# ------------------------------------------------------------------------ statistics
def _wstats(err, w, ref=None):
    w = w / w.sum()
    rms = np.sqrt((w * err ** 2).sum())
    bias = (w * err).sum()
    out = [rms, bias]
    if ref is not None:
        r = np.sqrt((w * ref ** 2).sum())
        out += [rms / r if r > 0 else np.nan, bias / r if r > 0 else np.nan]
    return np.array(out)


def _hier_bootstrap(groups, fn, n_boot, rng):
    """groups: list of (err, w, ref) per run. Resample runs, then rows within runs."""
    vals = []
    for _ in range(n_boot):
        pick = rng.integers(0, len(groups), len(groups))
        e, w, r = [], [], []
        for g in pick:
            ge, gw, gr = groups[g]
            idx = rng.integers(0, len(ge), len(ge))
            e.append(ge[idx]); w.append(gw[idx]); r.append(gr[idx])
        vals.append(fn(np.concatenate(e), np.concatenate(w), np.concatenate(r)))
    vals = np.array(vals)
    return np.nanpercentile(vals, 2.5, axis=0), np.nanpercentile(vals, 97.5, axis=0)


def _block(groups, scale, unit, n_boot, rng, voxel_um=None):
    groups = [g for g in groups if len(g[0])]
    if not groups:
        return None
    e = np.concatenate([g[0] for g in groups])
    w = np.concatenate([g[1] for g in groups])
    r = np.concatenate([g[2] for g in groups])
    fn = lambda e_, w_, r_: _wstats(e_, w_, r_)
    est = fn(e, w, r)
    lo, hi = _hier_bootstrap(groups, fn, n_boot, rng)
    out = {f"rms_{unit}": est[0] * scale, f"bias_{unit}": est[1] * scale,
           "rel_rms": est[2], "rel_bias": est[3],
           "ci95": {f"rms_{unit}": [lo[0] * scale, hi[0] * scale],
                    f"bias_{unit}": [lo[1] * scale, hi[1] * scale],
                    "rel_rms": [lo[2], hi[2]], "rel_bias": [lo[3], hi[3]]},
           "n": int(len(e))}
    if voxel_um:
        out["rms_vox"] = out[f"rms_{unit}"] / voxel_um
        out["bias_vox"] = out[f"bias_{unit}"] / voxel_um
    return out


# ------------------------------------------------------------------------ matching
def _match_faces(truth: GroundTruthState, est: EstimatorOutput):
    idx = truth.faces.index()
    rows, sign, seen = [], [], set()
    extra = 0
    for k, (a, b) in enumerate(np.asarray(est.face_pair, int)):
        key, s = ((a, b), 1.0) if a < b else ((b, a), -1.0)
        if key in idx and key not in seen:
            rows.append((k, idx[key])); sign.append(s); seen.add(key)
        else:
            extra += 1
    rows = np.array(rows, int).reshape(-1, 2)
    return rows[:, 0], rows[:, 1], np.array(sign), extra


def _truth_surface_distance(truth: GroundTruthState, pts: np.ndarray) -> np.ndarray:
    """Exact for analytic shapes; otherwise distance to the fine mesh."""
    a = truth.analytic or {}
    if a.get("type") == "sphere":
        return np.abs(np.linalg.norm(pts - np.asarray(a["center"]), axis=1) - a["radius"])
    if a.get("type") == "plane":
        n = np.asarray(a["normal"], float)
        return np.abs((pts - np.asarray(a["point"])) @ (n / np.linalg.norm(n)))
    if len(truth.mesh.triangles):
        return distance_to_mesh(pts, truth.mesh.vertices, truth.mesh.triangles)
    raise ValueError("truth has no mesh and no analytic surface")


# ------------------------------------------------------------------------ main
def evaluate(runs: list[tuple[GroundTruthState, EstimatorOutput]], *, voxel_um: float | None = None,
             n_boot: int = 2000, seed: int = 0, zero_tol_um: float = 1e-6,
             label: str | None = None) -> tuple[dict, list[dict]]:
    """Score runs. Returns (results dict, per-face CSV rows)."""
    rng = np.random.default_rng(seed)
    disp, curv, pdisp, pcurv, rows = [], [], [], [], []
    surf, tl_pos, tl_vel, qp_pos, qp_vel, floor = [], [], [], [], [], []
    n_truth = n_match = n_extra = 0
    walls, peaks = [], []
    names = {e.name for _, e in runs}
    for r, (truth, est) in enumerate(runs):
        f = truth.faces
        n_truth += len(f.pair)
        ke, kt, s, extra = _match_faces(truth, est)
        n_match += len(kt)
        n_extra += extra
        area = f.area[kt]
        if est.face_displacement is not None:
            d_est = s * np.asarray(est.face_displacement)[ke]
            d_true = f.displacement[kt]
            ok = np.isfinite(d_true) & np.isfinite(d_est)
            disp.append((d_est[ok] - d_true[ok], area[ok], d_true[ok]))
            z = ok & (np.abs(d_true) * UM <= zero_tol_um)
            if z.any():
                floor.append(np.abs(d_est[z]))
        else:
            d_est = np.full(len(kt), np.nan)
        if est.face_curvature is not None:
            k_est = s * np.asarray(est.face_curvature)[ke]
            k_true = f.curvature[kt]
            ok = np.isfinite(k_true) & np.isfinite(k_est)
            curv.append((k_est[ok] - k_true[ok], area[ok], k_true[ok]))
        else:
            k_est = np.full(len(kt), np.nan)
        for q in range(len(kt)):
            i, j = f.pair[kt[q]]
            rows.append(dict(run=r, estimator=est.name, i=int(i), j=int(j),
                             area_um2=float(area[q] * UM ** 2),
                             d_true_um=float(f.displacement[kt[q]] * UM),
                             d_est_um=float(d_est[q] * UM),
                             err_um=float((d_est[q] - f.displacement[kt[q]]) * UM),
                             k_true_per_um=float(f.curvature[kt[q]] / UM),
                             k_est_per_um=float(k_est[q] / UM)))
        # patches: truth = nearest truth triangle of the same face
        if est.patch_points is not None and len(truth.mesh.triangles):
            m = truth.mesh
            cen = m.vertices[m.triangles].mean(1)
            tarea = m.tri_area()
            fidx = truth.faces.index()
            pp = np.asarray(est.patch_pair, int)
            for (a, b) in {tuple(sorted(p)) for p in pp.tolist()}:
                if (a, b) not in fidx:
                    continue
                sel_t = np.flatnonzero(m.tri_face == fidx[(a, b)])
                sel_p = np.flatnonzero((pp.min(1) == a) & (pp.max(1) == b))
                sg = np.where(pp[sel_p, 0] < pp[sel_p, 1], 1.0, -1.0)
                _, nn = cKDTree(cen[sel_t]).query(est.patch_points[sel_p])
                tt = sel_t[nn]
                if est.patch_displacement is not None and len(m.tri_displacement):
                    pdisp.append((sg * est.patch_displacement[sel_p] - m.tri_displacement[tt],
                                  tarea[tt], m.tri_displacement[tt]))
                if est.patch_curvature is not None and len(m.tri_curvature):
                    pcurv.append((sg * est.patch_curvature[sel_p] - m.tri_curvature[tt],
                                  tarea[tt], m.tri_curvature[tt]))
        if est.surface_points is not None and len(est.surface_points):
            surf.append(_truth_surface_distance(truth, np.asarray(est.surface_points)))
        _junctions(truth, est, tl_pos, tl_vel, qp_pos, qp_vel)
        if est.wall_s is not None:
            walls.append(est.wall_s)
        if est.peak_gb is not None:
            peaks.append(est.peak_gb)

    res = dict(label=label, estimator=",".join(sorted(names)), n_runs=len(runs),
               voxel_um=voxel_um, n_faces_truth=n_truth, n_faces_matched=n_match,
               n_faces_extra=n_extra, n_faces_missing=n_truth - n_match,
               face_displacement=_block(disp, UM, "um", n_boot, rng, voxel_um),
               face_curvature=_block(curv, 1 / UM, "per_um", n_boot, rng),
               patch_displacement=_block(pdisp, UM, "um", n_boot, rng, voxel_um),
               patch_curvature=_block(pcurv, 1 / UM, "per_um", n_boot, rng))
    if surf:
        s = np.concatenate(surf) * UM
        res["surface"] = dict(mean_um=float(s.mean()), p95_um=float(np.percentile(s, 95)),
                              n=int(len(s)))
    res["junctions"] = {
        k: (dict(mean_um=float(np.mean(v) * UM), p95_um=float(np.percentile(v, 95) * UM), n=len(v))
            if v else None)
        for k, v in (("triple_line_position", np.concatenate(tl_pos).tolist() if tl_pos else []),
                     ("triple_line_velocity", np.concatenate(tl_vel).tolist() if tl_vel else []),
                     ("quad_point_position", qp_pos), ("quad_point_velocity", qp_vel))}
    res["noise_floor_um"] = (float(np.concatenate(floor).mean() * UM) if floor else None)
    res["cost"] = dict(wall_s_mean=float(np.mean(walls)) if walls else None,
                       wall_s_max=float(np.max(walls)) if walls else None,
                       peak_gb_max=float(np.max(peaks)) if peaks else None)
    res["mobility"] = _mobility(runs)
    return res, rows


def _junctions(truth, est, tl_pos, tl_vel, qp_pos, qp_vel):
    J = truth.junctions
    if est.tl_grains is not None and len(J.tl_grains):
        tkey = {tuple(sorted(g)): k for k, g in enumerate(J.tl_grains.tolist())}
        for k, g in enumerate(np.asarray(est.tl_grains).tolist()):
            key = tuple(sorted(g))
            if key not in tkey:
                continue
            pts = est.tl_points[est.tl_offsets[k]:est.tl_offsets[k + 1]]
            line = J.line(tkey[key])
            d, nv = point_polyline_distance(pts, line)
            tl_pos.append(d)
            if est.tl_velocity is not None and len(J.tl_velocity):
                tv = J.tl_velocity[J.tl_offsets[tkey[key]]:J.tl_offsets[tkey[key] + 1]]
                ev = est.tl_velocity[est.tl_offsets[k]:est.tl_offsets[k + 1]]
                tl_vel.append(np.linalg.norm(ev - tv[nv], axis=1))
    if est.qp_grains is not None and len(J.qp_grains):
        qkey = {tuple(sorted(g)): k for k, g in enumerate(J.qp_grains.tolist())}
        for k, g in enumerate(np.asarray(est.qp_grains).tolist()):
            key = tuple(sorted(g))
            if key in qkey:
                qp_pos.append(float(np.linalg.norm(est.qp_position[k] - J.qp_position[qkey[key]])))
                if est.qp_velocity is not None and len(J.qp_velocity):
                    qp_vel.append(float(np.linalg.norm(est.qp_velocity[k] - J.qp_velocity[qkey[key]])))


def _mobility(runs) -> dict | None:
    """Relative error of estimated M*gamma per class against the generating property model."""
    out = {}
    for truth, est in runs:
        if not est.class_M_gamma or not truth.property_model:
            continue
        pm = truth.property_model
        means = {c["name"]: c["M_gamma"]["mean"] for c in pm.get("classes", []) + [pm["background"]]}
        for name, v in est.class_M_gamma.items():
            if name in means:
                out.setdefault(name, []).append((v - means[name]) / means[name])
    if not out:
        return None
    return {k: dict(rel_error_mean=float(np.mean(v)), rel_error_rms=float(np.sqrt(np.mean(np.square(v)))),
                    n_runs=len(v)) for k, v in out.items()}


def write_results(res: dict, rows: list[dict], jsonl: str | Path, csv_path: str | Path | None = None) -> None:
    """Append one JSON line to `jsonl`; write per-face rows to `csv_path` (overwrite)."""
    with open(jsonl, "a") as fh:
        fh.write(json.dumps(res, default=_jd) + "\n")
    if csv_path is not None and rows:
        with open(csv_path, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)


def _jd(o):
    if isinstance(o, np.generic):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    raise TypeError(type(o))
