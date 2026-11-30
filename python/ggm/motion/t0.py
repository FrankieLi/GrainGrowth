"""T0 analytic bed: closed-form shapes and flows written as groundtruth states, and the
independent checks of every recorded quantity (judging rule G1 to G5 of PLAN.md, T0).

Shapes (static): sphere, cylinder, inclined plane, torus, saddle. Flows (exact): shrinking
sphere R^2 = R0^2 - 4 M gamma t, shrinking cylinder R^2 = R0^2 - 2 M gamma t, translating
inclined plane (constant c, and c = 0 as the zero-motion bed). Time unit "interval"; states
one interval apart with v dt / h near 1 at h = 4 um. Lengths in mm, coordinates (z, y, x),
signs as in docs/boundary_motion/groundtruth_format.md (D-20261130-N23).

Checks:
- G1 `mesh_checks`: fine-mesh area (and enclosed volume for closed shapes) against the
  closed form.
- G2 `mesh_checks`: cotangent mean curvature at interior mesh vertices against the recorded
  per-triangle kappa averaged to the vertex (area weights).
- G3 `kinematic_check`: stored mesh vertices moved by v n delta (stored velocity, analytic
  face normal) against the exact surface of the flow at t + delta.
- G4, G5 `voxel_volume_check`: voxel volume of the inside grain from the virtual experiment
  (centre sampling) against the closed form, and the radius it implies.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from . import meshgeom as mg
from .analytic import shape_from_spec
from .groundtruth import FaceTable, Grains, GroundTruthState, PatchMesh, load_state, save_state
from .vexp import VirtualExperiment

UM = 1e-3
H = 4 * UM                      # measurement spacing the bed is built for
EDGE = H / 10                   # fine-mesh spacing: 10 times finer than h
BOX = 160 * UM                  # 40^3 voxels at 4 um
DOMAIN = {"lo": [0.0, 0.0, 0.0], "hi": [BOX, BOX, BOX]}
CENTRE = np.array([80.3, 79.6, 80.1]) * UM     # off the voxel lattice on purpose


# ====================================================================== states
def shape_state(state_id: str, spec: dict, time: float, *, domain: dict = DOMAIN,
                edge: float = EDGE, v_geo: float = 0.0, d_geo: float | None = None,
                prev_state: str | None = None, dt: float | None = None,
                M_gamma: float | None = None, time_unit: str = "interval",
                notes: str = "") -> GroundTruthState:
    """Two-grain groundtruth state of an analytic shape with uniform normal velocity.

    `v_geo` and `d_geo` are the velocity and the displacement since `prev_state` along the
    outward normal (inside or below grain growing is positive); the face (i, j) gets them
    times `face_sign`. With `M_gamma`, faces carry M = M_gamma and gamma = 1 (the product is
    what the flow fixes)."""
    sh = shape_from_spec(spec, domain)
    s = sh.face_sign
    faces = FaceTable.empty_like_pairs([sh.pair])
    area = sh.area()
    faces.area[:] = area
    faces.velocity[:] = s * v_geo
    faces.curvature[:] = s * sh.mean_kappa()
    faces.displacement[:] = np.nan if d_geo is None else s * d_geo
    if M_gamma is not None:
        faces.M[:], faces.gamma[:] = M_gamma, 1.0
    if spec["type"] == "plane":
        faces.plane[0] = s * sh.n
    V, F = sh.mesh(edge)
    if s < 0:
        F = F[:, ::-1]
    F = np.ascontiguousarray(F, dtype=np.int32)
    nt = len(F)
    mesh = PatchMesh(vertices=V, triangles=F, tri_face=np.zeros(nt, np.int32),
                     tri_velocity=np.full(nt, s * v_geo),
                     tri_curvature=s * sh.kappa(mg.tri_centroids(V, F)),
                     tri_displacement=np.full(nt, faces.displacement[0]))
    lo, hi = np.asarray(domain["lo"]), np.asarray(domain["hi"])
    vol_in = sh.volume()
    rate = area * v_geo                       # uniform normal velocity: dV/dt = v A
    grains = Grains(grain_id=np.array([sh.lab_in, sh.lab_out], np.int64),
                    volume=np.array([vol_in, float(np.prod(hi - lo)) - vol_in]),
                    volume_rate=np.array([rate, -rate]), quat=np.full((2, 4), np.nan))
    return GroundTruthState(state_id=state_id, time=float(time), faces=faces, grains=grains,
                            mesh=mesh, time_unit=time_unit, prev_state=prev_state, dt=dt,
                            analytic=spec, domain=domain,
                            notes=notes or f"T0 analytic {spec['type']}")


# ====================================================================== flows
@dataclass
class SphereFlow:
    """Curvature flow of a sphere of grain `inside`: R^2 = R0^2 - 4 M gamma t."""
    center: tuple
    R0: float
    M_gamma: float
    inside: int = 1
    outside: int = 2
    kind = "sphere"

    def position(self, t):                     # radius
        return np.sqrt(self.R0 ** 2 - 4 * self.M_gamma * t)

    def v_geo(self, t):                        # dR/dt = M gamma kappa_geo = -2 M gamma / R
        return -2 * self.M_gamma / self.position(t)

    def spec(self, t):
        return {"type": "sphere", "center": list(map(float, self.center)),
                "radius": float(self.position(t)), "inside": self.inside,
                "outside": self.outside}


@dataclass
class CylinderFlow:
    """Curvature flow of a cylinder of grain `inside`: R^2 = R0^2 - 2 M gamma t."""
    point: tuple
    axis: tuple
    R0: float
    M_gamma: float
    inside: int = 1
    outside: int = 2
    kind = "cylinder"

    def position(self, t):
        return np.sqrt(self.R0 ** 2 - 2 * self.M_gamma * t)

    def v_geo(self, t):
        return -self.M_gamma / self.position(t)

    def spec(self, t):
        return {"type": "cylinder", "point": list(map(float, self.point)),
                "axis": list(map(float, self.axis)), "radius": float(self.position(t)),
                "inside": self.inside, "outside": self.outside}


@dataclass
class PlaneFlow:
    """Inclined plane translating along its normal at constant c (c = 0: zero motion)."""
    point: tuple
    normal: tuple
    c: float
    below: int = 1
    above: int = 2
    kind = "plane"
    M_gamma = None

    def position(self, t):
        return self.c * t

    def v_geo(self, t):
        return self.c

    def spec(self, t):
        n = np.asarray(self.normal, float)
        n = n / np.linalg.norm(n)
        return {"type": "plane", "point": (np.asarray(self.point) + self.c * t * n).tolist(),
                "normal": n.tolist(), "below": self.below, "above": self.above}


def flow_states(flow, n_states: int, dt: float = 1.0, *, edge: float = EDGE,
                domain: dict = DOMAIN) -> list[GroundTruthState]:
    out = []
    for k in range(n_states):
        t = k * dt
        d = None if k == 0 else float(flow.position(t) - flow.position(t - dt))
        out.append(shape_state(f"s{k}", flow.spec(t), t, domain=domain, edge=edge,
                               v_geo=float(flow.v_geo(t)), d_geo=d,
                               prev_state=None if k == 0 else f"s{k - 1}",
                               dt=None if k == 0 else dt, M_gamma=flow.M_gamma,
                               notes=f"T0 flow {flow.kind}"))
    return out


# ====================================================================== the bed
# M gamma chosen so the first interval moves the boundary by h: 40 -> 36 um
_MG_SPHERE = (40.0 ** 2 - 36.0 ** 2) / 4 * UM ** 2      # mm^2 per interval
_MG_CYL = (40.0 ** 2 - 36.0 ** 2) / 2 * UM ** 2
PLANE_NORMAL = (0.8, 0.5, 0.33)


def static_specs() -> dict:
    c = CENTRE.tolist()
    return {
        "sphere": {"type": "sphere", "center": c, "radius": 40 * UM, "inside": 1,
                   "outside": 2},
        "cylinder": {"type": "cylinder", "point": c, "axis": [0.0, 0.0, 1.0],
                     "radius": 40 * UM, "inside": 1, "outside": 2},
        "plane": {"type": "plane", "point": c, "normal": list(PLANE_NORMAL), "below": 1,
                  "above": 2},
        # inside label larger than outside: the face normal points into the tube
        "torus": {"type": "torus", "center": c, "axis": [0.9, 0.3, 0.3], "R": 40 * UM,
                  "r": 16 * UM, "inside": 2, "outside": 1},
        "saddle": {"type": "saddle", "point": c, "axis": [1.0, 0.0, 0.0],
                   "dir": [0.0, float(np.cos(0.5)), float(np.sin(0.5))], "a": 120 * UM,
                   "below": 1, "above": 2},
    }


def flows() -> dict:
    n = np.asarray(PLANE_NORMAL) / np.linalg.norm(PLANE_NORMAL)
    return {
        "sphere_shrink": (SphereFlow(tuple(CENTRE), 40 * UM, _MG_SPHERE), 5),
        "cylinder_shrink": (CylinderFlow(tuple(CENTRE), (0.0, 0.0, 1.0), 40 * UM, _MG_CYL), 5),
        "plane_translate": (PlaneFlow(tuple(CENTRE - 8 * UM * n), PLANE_NORMAL, 4 * UM), 5),
        "plane_static": (PlaneFlow(tuple(CENTRE), PLANE_NORMAL, 0.0), 3),
    }


def write_bed(out: str | Path, *, edge: float = EDGE) -> dict:
    """Write every shape and flow under `out/<name>/s<k>.{json,npz}`; returns the manifest
    (also written to `out/bed.json`)."""
    out = Path(out)
    manifest = {}
    for name, spec in static_specs().items():
        d = out / name
        d.mkdir(parents=True, exist_ok=True)
        save_state(shape_state("s0", spec, 0.0, edge=edge), d / "s0")
        manifest[name] = {"kind": "shape", "states": [str(d / "s0")]}
    for name, (flow, n) in flows().items():
        d = out / name
        d.mkdir(parents=True, exist_ok=True)
        paths = []
        for st in flow_states(flow, n, edge=edge):
            save_state(st, d / st.state_id)
            paths.append(str(d / st.state_id))
        manifest[name] = {"kind": "flow", "states": paths}
    (out / "bed.json").write_text(json.dumps(manifest, indent=1) + "\n")
    return manifest


# ====================================================================== G1, G2
def mesh_checks(state: GroundTruthState, *, keep_samples: int = 0, seed: int = 0) -> dict:
    """G1 (area, volume) and G2 (cotangent kappa) for one state's fine mesh."""
    sh = shape_from_spec(state.analytic, state.domain)
    s = sh.face_sign
    V, F = state.mesh.vertices, state.mesh.triangles.astype(np.int64)
    out = {"type": state.analytic["type"], "n_triangles": int(len(F)),
           "mean_edge_um": float(mg.edge_lengths(V, F).mean() / UM)}
    area = mg.mesh_area(V, F)
    out["area_rel_err"] = float(area / sh.area() - 1)
    out["face_area_rel_err"] = float(state.faces.area[0] / sh.area() - 1)
    if sh.closed:
        out["volume_rel_err"] = float(s * mg.mesh_volume(V, F) / sh.volume() - 1)
    # G2
    kd, av = mg.discrete_kappa(V, F, s * sh.normal(V))
    kr = mg.vertex_mean(F, state.mesh.tri_curvature, mg.tri_areas(V, F), len(V))
    ok = ~mg.boundary_vertices(F, len(V))
    kd, kr, av = kd[ok], kr[ok], av[ok]
    err = kd - kr
    scale = float(np.abs(kr).max())
    out["kappa_scale_per_um"] = scale * UM
    out["kappa_abs_rms_per_um"] = float(np.sqrt((av * err ** 2).sum() / av.sum()) * UM)
    if scale == 0:                       # plane: judged on the absolute value
        out["kappa_metric"] = "max |kappa_d| (1/um)"
        out["kappa_rel_rms"] = None
        out["kappa_max_abs_per_um"] = float(np.abs(kd).max() * UM)
        out["kappa_sign_mismatch"] = 0
    else:
        if out["type"] == "saddle":
            out["kappa_metric"] = "rms / max |kappa|"
            rel = np.sqrt((av * err ** 2).sum() / av.sum()) / scale
        else:
            out["kappa_metric"] = "relative rms"
            rel = np.sqrt((av * (err / kr) ** 2).sum() / av.sum())
        out["kappa_rel_rms"] = float(rel)
        big = np.abs(kr) > 0.05 * scale
        out["kappa_sign_mismatch"] = int((np.sign(kd[big]) != np.sign(kr[big])).sum())
        out["kappa_n_signed"] = int(big.sum())
    if keep_samples:
        idx = np.random.default_rng(seed).choice(len(kd), min(keep_samples, len(kd)),
                                                 replace=False)
        out["samples"] = {"kappa_recorded": kr[idx], "kappa_discrete": kd[idx]}
    return out


def g1_pass(m: dict, tol: float = 1e-3) -> bool:
    return abs(m["area_rel_err"]) <= tol and abs(m.get("volume_rel_err", 0.0)) <= tol


def g2_pass(m: dict, tol: float = 0.01, flat_tol_per_um: float = 1e-9) -> bool:
    if m["kappa_rel_rms"] is None:
        return m["kappa_max_abs_per_um"] <= flat_tol_per_um
    return m["kappa_rel_rms"] <= tol and m["kappa_sign_mismatch"] == 0


# ====================================================================== G3
def kinematic_check(flow, state: GroundTruthState, fractions=(1 / 10, 1 / 30, 1 / 100, 1 / 300),
                    dt: float = 1.0, max_points: int = 20000) -> dict:
    """Move stored mesh vertices by v n delta (v: stored per-triangle velocity averaged to the
    vertex, n: analytic face normal) and measure their distance to the exact surface of the
    flow at t + delta. Returns residuals (max over points, mm) and their ratio to |v| delta."""
    V, F = state.mesh.vertices, state.mesh.triangles.astype(np.int64)
    step = max(1, len(V) // max_points)
    idx = np.arange(0, len(V), step)
    sh = shape_from_spec(state.analytic, state.domain)
    v = mg.vertex_mean(F, state.mesh.tri_velocity, np.ones(len(F)), len(V))[idx]
    n = sh.face_sign * sh.normal(V[idx])
    deltas = np.asarray(fractions) * dt
    res, rel = [], []
    for d in deltas:
        nxt = shape_from_spec(flow.spec(state.time + d), state.domain)
        r = np.abs(nxt.signed_distance(V[idx] + (v * d)[:, None] * n)).max()
        res.append(float(r))
        vmax = float(np.abs(v).max())
        rel.append(float(r / (vmax * d)) if vmax > 0 else None)
    out = {"state": state.state_id, "fractions": list(map(float, fractions)),
           "residual_um": [r / UM for r in res], "rel": rel, "v_um": float(v.mean() / UM)}
    if rel[0] is None:
        out.update(slope=None, exact=bool(max(res) < 1e-12), rel_at_1_100=None)
    else:
        exact = max(rel) < 1e-9
        out["exact"] = bool(exact)
        out["slope"] = None if exact else float(np.polyfit(np.log(deltas), np.log(res), 1)[0])
        k = int(np.argmin(np.abs(np.asarray(fractions) - 0.01)))
        out["rel_at_1_100"] = rel[k]
    return out


def g3_pass(k: dict) -> bool:
    if k["exact"]:
        return True
    return k["slope"] >= 1.0 and k["rel_at_1_100"] < 0.01


# ====================================================================== G4, G5
def g4_specs(rng: np.random.Generator, h: float = H) -> dict:
    """One random placement of each solid used by G4 and G5: sub-voxel offsets, and a random
    axis for the torus (the cylinder axis stays along x so its volume in the box is closed
    form)."""
    off = rng.uniform(-h / 2, h / 2, 3)
    c = (np.full(3, BOX / 2) + off).tolist()
    ax = rng.normal(size=3)
    return {
        "sphere": {"type": "sphere", "center": c, "radius": 40 * UM, "inside": 1,
                   "outside": 2},
        "cylinder": {"type": "cylinder", "point": c, "axis": [0.0, 0.0, 1.0],
                     "radius": 40 * UM, "inside": 1, "outside": 2},
        "torus": {"type": "torus", "center": c, "axis": (ax / np.linalg.norm(ax)).tolist(),
                  "R": 40 * UM, "r": 16 * UM, "inside": 1, "outside": 2},
    }


def _extent(spec) -> tuple[np.ndarray, np.ndarray]:
    lo, hi = np.asarray(DOMAIN["lo"]), np.asarray(DOMAIN["hi"])
    t = spec["type"]
    if t == "sphere":
        c, e = np.asarray(spec["center"]), spec["radius"]
    elif t == "torus":
        c, e = np.asarray(spec["center"]), spec["R"] + spec["r"]
    else:
        c, e = np.asarray(spec["point"]), spec["radius"]
    a, b = c - e, c + e
    if t == "cylinder":
        k = int(np.argmax(np.abs(spec["axis"])))
        a[k], b[k] = lo[k], hi[k]
    return np.maximum(a, lo), np.minimum(b, hi)


def voxel_volume(spec: dict, h: float) -> float:
    """Volume of the inside grain counted on the virtual-experiment lattice of spacing h
    (centre sampling; the lattice of the box, restricted to the shape's bounding box)."""
    lo, hi = _extent(spec)
    lo_g = np.floor(lo / h) * h
    hi_g = np.ceil(hi / h) * h
    ve = VirtualExperiment.covering(lo_g, hi_g, h, sampling="centre")
    st = GroundTruthState(state_id="g4", time=0.0, faces=FaceTable.empty_like_pairs([[1, 2]]),
                          analytic=spec)
    lab = ve.run(st).labels
    return float((lab == spec["inside"]).sum() * h ** 3)


def implied_radius(spec: dict, vol: float) -> tuple[float, float]:
    """(radius from the voxel volume, true radius): sphere and cylinder radius, torus tube r."""
    t = spec["type"]
    if t == "sphere":
        return (3 * vol / (4 * np.pi)) ** (1 / 3), spec["radius"]
    if t == "cylinder":
        return np.sqrt(vol / (np.pi * BOX)), spec["radius"]
    return np.sqrt(vol / (2 * np.pi ** 2 * spec["R"])), spec["r"]


def voxel_volume_check(n_place: int = 8, spacings=(4.0, 2.0, 1.0), seed: int = 0) -> list[dict]:
    """Rows (shape, placement, h_um, volume and radius relative errors) for G4 and G5."""
    rng = np.random.default_rng(seed)
    rows = []
    for p in range(n_place):
        for name, spec in g4_specs(rng).items():
            exact = shape_from_spec(spec, DOMAIN).volume()
            for h_um in spacings:
                vol = voxel_volume(spec, h_um * UM)
                r_est, r_true = implied_radius(spec, vol)
                rows.append(dict(shape=name, placement=p, h_um=h_um,
                                 volume_rel_err=vol / exact - 1,
                                 radius_rel_err=r_est / r_true - 1))
    return rows


def g5_slopes(rows: list[dict]) -> dict:
    """Per shape: mean |volume error| per h and the log-log slope over h."""
    out = {}
    for name in sorted({r["shape"] for r in rows}):
        hs = sorted({r["h_um"] for r in rows if r["shape"] == name})
        err = [float(np.mean([abs(r["volume_rel_err"]) for r in rows
                              if r["shape"] == name and r["h_um"] == h])) for h in hs]
        slope = float(np.polyfit(np.log(hs), np.log(err), 1)[0])
        out[name] = {"h_um": hs, "mean_abs_rel_err": err, "slope": slope}
    return out


def load_bed(manifest: dict) -> dict:
    return {name: [load_state(p) for p in m["states"]] for name, m in manifest.items()}
