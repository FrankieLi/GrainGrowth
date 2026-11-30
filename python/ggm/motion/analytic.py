"""Closed-form label fields and groundtruth builders (enough for I0; T0 extends this).

An analytic spec is a JSON dict stored in the groundtruth header under "analytic":
- {"type": "sphere", "center": [z,y,x], "radius": r, "inside": i, "outside": j}
- {"type": "plane", "point": [z,y,x], "normal": [nz,ny,nx], "below": i, "above": j}
  ("below" is the side the normal points away from)
Lengths in mm.
"""
from __future__ import annotations

from typing import Callable

import numpy as np

from .groundtruth import FaceTable, Grains, GroundTruthState, PatchMesh


def label_fn(spec: dict) -> Callable[[np.ndarray], np.ndarray]:
    """Callable mapping points (N, 3) in mm (z, y, x) to integer labels."""
    t = spec["type"]
    if t == "sphere":
        c = np.asarray(spec["center"], float)
        r2 = float(spec["radius"]) ** 2
        i, j = int(spec["inside"]), int(spec["outside"])
        return lambda p: np.where(((p - c) ** 2).sum(-1) < r2, i, j).astype(np.int32)
    if t == "plane":
        p0 = np.asarray(spec["point"], float)
        n = np.asarray(spec["normal"], float)
        n = n / np.linalg.norm(n)
        i, j = int(spec["below"]), int(spec["above"])
        return lambda p: np.where((p - p0) @ n < 0, i, j).astype(np.int32)
    raise ValueError(f"unknown analytic type {t!r}")


def icosphere(level: int) -> tuple[np.ndarray, np.ndarray]:
    """Unit icosphere with outward-oriented triangles (right-hand rule, x-y-z order)."""
    t = (1 + 5 ** 0.5) / 2
    v = np.array([[-1, t, 0], [1, t, 0], [-1, -t, 0], [1, -t, 0], [0, -1, t], [0, 1, t],
                  [0, -1, -t], [0, 1, -t], [t, 0, -1], [t, 0, 1], [-t, 0, -1], [-t, 0, 1]],
                 float)
    f = np.array([[0, 11, 5], [0, 5, 1], [0, 1, 7], [0, 7, 10], [0, 10, 11], [1, 5, 9],
                  [5, 11, 4], [11, 10, 2], [10, 7, 6], [7, 1, 8], [3, 9, 4], [3, 4, 2],
                  [3, 2, 6], [3, 6, 8], [3, 8, 9], [4, 9, 5], [2, 4, 11], [6, 2, 10],
                  [8, 6, 7], [9, 8, 1]])
    v /= np.linalg.norm(v, axis=1, keepdims=True)
    for _ in range(level):
        cache: dict = {}
        verts = list(v)

        def mid(a, b):
            key = (min(a, b), max(a, b))
            if key not in cache:
                m = verts[a] + verts[b]
                verts.append(m / np.linalg.norm(m))
                cache[key] = len(verts) - 1
            return cache[key]
        nf = []
        for a, b, c in f:
            ab, bc, ca = mid(a, b), mid(b, c), mid(c, a)
            nf += [[a, ab, ca], [b, bc, ab], [c, ca, bc], [ab, bc, ca]]
        v, f = np.array(verts), np.array(nf)
    return v, f


def sphere_state(state_id: str, center, radius: float, time: float, *, inside: int = 1,
                 outside: int = 2, velocity: float = 0.0, prev_radius: float | None = None,
                 prev_state: str | None = None, dt: float | None = None,
                 domain: dict | None = None, mesh_level: int = 5) -> GroundTruthState:
    """Two-grain state: sphere `inside` in matrix `outside`, radius in mm.

    `velocity` is dR/dt (mm/time). With the face (i, j) = (min, max) of the two labels, the
    normal points from i to j; it is the outward normal when inside < outside.
    """
    c = np.asarray(center, float)
    i, j = min(inside, outside), max(inside, outside)
    s = 1.0 if inside == i else -1.0          # outward normal is +n when the sphere is grain i
    faces = FaceTable.empty_like_pairs([[i, j]])
    faces.area[:] = 4 * np.pi * radius ** 2
    faces.velocity[:] = s * velocity
    faces.curvature[:] = -s * 2.0 / radius     # centre of curvature is inside the sphere
    if prev_radius is not None:
        faces.displacement[:] = s * (radius - prev_radius)
    v, f = icosphere(mesh_level)
    if s < 0:
        f = f[:, ::-1]
    n_t = len(f)
    mesh = PatchMesh(vertices=c + radius * v[:, ::-1], triangles=f,
                     tri_face=np.zeros(n_t, dtype=np.int64),
                     tri_velocity=np.full(n_t, faces.velocity[0]),
                     tri_curvature=np.full(n_t, faces.curvature[0]),
                     tri_displacement=np.full(n_t, faces.displacement[0]))
    # icosphere is built in (x, y, z); reordering columns to (z, y, x) is an odd permutation,
    # so the vertex order is reversed to keep np.cross(v1 - v0, v2 - v0) along +n
    mesh.triangles = mesh.triangles[:, ::-1].copy()
    vol_in = 4 / 3 * np.pi * radius ** 3
    rate_in = 4 * np.pi * radius ** 2 * velocity
    grains = Grains(grain_id=np.array([inside, outside]),
                    volume=np.array([vol_in, np.nan]), volume_rate=np.array([rate_in, -rate_in]),
                    quat=np.full((2, 4), np.nan))
    spec = {"type": "sphere", "center": c.tolist(), "radius": radius,
            "inside": inside, "outside": outside}
    return GroundTruthState(state_id=state_id, time=time, faces=faces, grains=grains, mesh=mesh,
                            prev_state=prev_state, dt=dt, analytic=spec, domain=domain,
                            notes="analytic sphere")
