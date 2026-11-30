"""Groundtruth record of one simulated state: one `.npz` of arrays plus a `.json` header.

Format specification: docs/boundary_motion/groundtruth_format.md (format "ggm-groundtruth",
version 1). Everything optional is stored as an empty array, so readers never branch on key
presence. Lengths in mm, time in the header's `time_unit`, coordinates (z, y, x).
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field, asdict
from pathlib import Path

import numpy as np

FORMAT = "ggm-groundtruth"
VERSION = 1


def _f(n: int, *shape: int) -> np.ndarray:
    return np.full((n, *shape), np.nan)


@dataclass
class FaceTable:
    """Per-face (grain pair) groundtruth. Row k is the face pair[k] = (i, j), i < j."""
    pair: np.ndarray                       # (Nf, 2) int64
    area: np.ndarray                       # (Nf,) mm^2
    velocity: np.ndarray                   # (Nf,) area-weighted mean normal velocity, mm/time
    curvature: np.ndarray                  # (Nf,) area-weighted mean kappa = k1 + k2, 1/mm
    displacement: np.ndarray               # (Nf,) mean normal displacement since prev state, mm
    M: np.ndarray                          # (Nf,) mobility (mm^4/(J time) or model units)
    gamma: np.ndarray                      # (Nf,) energy (J/mm^2 or model units)
    cls: np.ndarray                        # (Nf,) int: index into property_model classes, with
                                           # len(classes) = background; -1 = no class assigned
    plane: np.ndarray                      # (Nf, 3) mean unit normal (i -> j), NaN if undefined

    @staticmethod
    def empty_like_pairs(pair: np.ndarray) -> "FaceTable":
        pair = np.asarray(pair, dtype=np.int64).reshape(-1, 2)
        n = len(pair)
        return FaceTable(pair=pair, area=_f(n), velocity=_f(n), curvature=_f(n),
                         displacement=_f(n), M=_f(n), gamma=_f(n),
                         cls=np.full(n, -1, dtype=np.int64), plane=_f(n, 3))

    def index(self) -> dict:
        return {(int(a), int(b)): k for k, (a, b) in enumerate(self.pair)}


@dataclass
class PatchMesh:
    """Fine triangle mesh of all boundaries. Triangle normals (right-hand rule over the
    vertex order) point from grain pair[tri_face][0] into pair[tri_face][1]."""
    vertices: np.ndarray = field(default_factory=lambda: np.zeros((0, 3)))
    triangles: np.ndarray = field(default_factory=lambda: np.zeros((0, 3), dtype=np.int64))
    tri_face: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.int64))
    tri_velocity: np.ndarray = field(default_factory=lambda: np.zeros(0))
    tri_curvature: np.ndarray = field(default_factory=lambda: np.zeros(0))
    tri_displacement: np.ndarray = field(default_factory=lambda: np.zeros(0))

    def tri_area(self) -> np.ndarray:
        v = self.vertices[self.triangles]
        return 0.5 * np.linalg.norm(np.cross(v[:, 1] - v[:, 0], v[:, 2] - v[:, 0]), axis=1)


@dataclass
class Junctions:
    """Triple lines (1-junctions) as polylines and quadruple points (0-junctions)."""
    tl_grains: np.ndarray = field(default_factory=lambda: np.zeros((0, 3), dtype=np.int64))
    tl_offsets: np.ndarray = field(default_factory=lambda: np.zeros(1, dtype=np.int64))
    tl_points: np.ndarray = field(default_factory=lambda: np.zeros((0, 3)))
    tl_velocity: np.ndarray = field(default_factory=lambda: np.zeros((0, 3)))
    qp_grains: np.ndarray = field(default_factory=lambda: np.zeros((0, 4), dtype=np.int64))
    qp_position: np.ndarray = field(default_factory=lambda: np.zeros((0, 3)))
    qp_velocity: np.ndarray = field(default_factory=lambda: np.zeros((0, 3)))

    def line(self, k: int) -> np.ndarray:
        return self.tl_points[self.tl_offsets[k]:self.tl_offsets[k + 1]]


@dataclass
class Grains:
    grain_id: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.int64))
    volume: np.ndarray = field(default_factory=lambda: np.zeros(0))        # mm^3
    volume_rate: np.ndarray = field(default_factory=lambda: np.zeros(0))   # mm^3/time
    quat: np.ndarray = field(default_factory=lambda: np.zeros((0, 4)))     # passive, (w,x,y,z)


@dataclass
class FineLabels:
    labels: np.ndarray = field(default_factory=lambda: np.zeros((0, 0, 0), dtype=np.int32))
    spacing: np.ndarray = field(default_factory=lambda: np.zeros(3))      # (dz, dy, dx) mm
    origin: np.ndarray = field(default_factory=lambda: np.zeros(3))       # centre of voxel 0

    @property
    def present(self) -> bool:
        return self.labels.size > 0


@dataclass
class GroundTruthState:
    state_id: str
    time: float
    faces: FaceTable
    grains: Grains = field(default_factory=Grains)
    mesh: PatchMesh = field(default_factory=PatchMesh)
    junctions: Junctions = field(default_factory=Junctions)
    fine: FineLabels = field(default_factory=FineLabels)
    time_unit: str = "min"
    prev_state: str | None = None          # state the displacements are measured from
    dt: float | None = None                # time since prev_state
    analytic: dict | None = None           # closed-form description, if any (see format doc)
    domain: dict | None = None             # {"lo": [z,y,x], "hi": [z,y,x]} in mm
    property_model: dict | None = None     # the PropertyModel JSON that assigned M, gamma
    events: list = field(default_factory=list)
    notes: str = ""

    def validate(self) -> None:
        f = self.faces
        n = len(f.pair)
        if n and not np.all(f.pair[:, 0] < f.pair[:, 1]):
            raise ValueError("face pairs must be ordered i < j")
        if len({tuple(p) for p in f.pair.tolist()}) != n:
            raise ValueError("duplicate face pairs")
        for name in ("area", "velocity", "curvature", "displacement", "M", "gamma", "cls"):
            if getattr(f, name).shape != (n,):
                raise ValueError(f"faces.{name} must have shape ({n},)")
        if f.plane.shape != (n, 3):
            raise ValueError("faces.plane must be (Nf, 3)")
        m = self.mesh
        t = len(m.triangles)
        for name in ("tri_face", "tri_velocity", "tri_curvature", "tri_displacement"):
            a = getattr(m, name)
            if len(a) not in (0, t) or (name == "tri_face" and len(a) != t):
                raise ValueError(f"mesh.{name} must have length {t}")
        if t and (m.tri_face.min() < 0 or m.tri_face.max() >= n):
            raise ValueError("mesh.tri_face out of range")
        j = self.junctions
        if len(j.tl_offsets) != len(j.tl_grains) + 1 or np.any(np.diff(j.tl_offsets) < 0) \
                or j.tl_offsets[-1] != len(j.tl_points):
            raise ValueError("junction offsets inconsistent")
        if len(j.tl_velocity) not in (0, len(j.tl_points)):
            raise ValueError("tl_velocity must match tl_points")
        if self.prev_state is not None and self.dt is None:
            raise ValueError("dt is required with prev_state")


_GROUPS = {"faces": FaceTable, "grains": Grains, "mesh": PatchMesh,
           "junctions": Junctions, "fine": FineLabels}


def save_state(state: GroundTruthState, path: str | Path) -> tuple[Path, Path]:
    """Write `<path>.npz` and `<path>.json` (the suffix of `path` is ignored)."""
    state.validate()
    base = Path(path).with_suffix("")
    arrays = {}
    for g in _GROUPS:
        for k, v in asdict(getattr(state, g)).items():
            arrays[f"{g}/{k}"] = np.asarray(v)
    npz = base.with_suffix(".npz")
    np.savez_compressed(npz, **arrays)
    header = dict(format=FORMAT, version=VERSION, state_id=state.state_id, time=state.time,
                  time_unit=state.time_unit, length_unit="mm", axes="zyx",
                  prev_state=state.prev_state, dt=state.dt, analytic=state.analytic,
                  domain=state.domain, property_model=state.property_model,
                  events=state.events, notes=state.notes, arrays=npz.name,
                  counts=dict(faces=len(state.faces.pair), grains=len(state.grains.grain_id),
                              triangles=len(state.mesh.triangles),
                              triple_lines=len(state.junctions.tl_grains),
                              quad_points=len(state.junctions.qp_grains),
                              fine_shape=list(state.fine.labels.shape)))
    js = base.with_suffix(".json")
    js.write_text(json.dumps(header, indent=1, default=_json_default) + "\n")
    return npz, js


def load_state(path: str | Path) -> GroundTruthState:
    base = Path(path).with_suffix("")
    header = json.loads(base.with_suffix(".json").read_text())
    if header.get("format") != FORMAT:
        raise ValueError(f"not a {FORMAT} file: {base}")
    if header["version"] > VERSION:
        raise ValueError(f"format version {header['version']} is newer than {VERSION}")
    z = np.load(base.with_suffix(".npz"))
    parts = {}
    for g, cls in _GROUPS.items():
        parts[g] = cls(**{k.split("/", 1)[1]: z[k] for k in z.files if k.startswith(g + "/")})
    st = GroundTruthState(state_id=header["state_id"], time=header["time"],
                          time_unit=header["time_unit"], prev_state=header["prev_state"],
                          dt=header["dt"], analytic=header["analytic"], domain=header["domain"],
                          property_model=header["property_model"], events=header["events"],
                          notes=header["notes"], **parts)
    st.validate()
    return st


def _json_default(o):
    if isinstance(o, np.generic):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    raise TypeError(type(o))
