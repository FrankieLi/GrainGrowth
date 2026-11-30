"""Closed-form shapes, label fields and groundtruth builders (I0, extended in T0).

An analytic spec is a JSON dict stored in the groundtruth header under "analytic":
- {"type": "sphere", "center": [z,y,x], "radius": r, "inside": i, "outside": j}
- {"type": "plane", "point": [z,y,x], "normal": [nz,ny,nx], "below": i, "above": j}
  ("below" is the side the normal points away from)
- {"type": "cylinder", "point": [z,y,x], "axis": [az,ay,ax], "radius": r,
   "inside": i, "outside": j} (infinite; clipped to the domain where a domain is needed)
- {"type": "torus", "center": [z,y,x], "axis": [az,ay,ax], "R": R, "r": r,
   "inside": i, "outside": j} (R from the axis to the tube centre, r the tube radius)
- {"type": "saddle", "point": [z,y,x], "axis": [e3], "dir": [e1], "a": a,
   "below": i, "above": j}: the graph z' = (x'^2 - y'^2) / (2 a) in the frame (e1, e2, e3)
  at `point`, with e2 = cross(e3, e1) and x', y', z' the coordinates along e1, e2, e3
Lengths in mm.

`shape_from_spec` returns a `Shape` with an inside test, the exact outward normal and
curvature on the surface, signed distance (exact for every type except the saddle, which is
projected numerically), area and volume (closed form; within the domain for the open
cylinder, plane and saddle, the saddle's area by Gauss quadrature), and a fine mesh.
"Outward" means from the inside (or below) grain to the outside (or above) grain; the
geometric curvature is positive when the centre of curvature lies outside. A face (i, j) of
the groundtruth convention gets both multiplied by `Shape.face_sign` (+1 when the inside
label is the smaller one).
"""
from __future__ import annotations

from typing import Callable

import numpy as np

from . import meshgeom as mg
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
    if t in SHAPES:
        sh = shape_from_spec(spec)
        return lambda p: np.where(sh.inside(p), sh.lab_in, sh.lab_out).astype(np.int32)
    raise ValueError(f"unknown analytic type {t!r}")


def surface_distance(spec: dict, pts: np.ndarray) -> np.ndarray | None:
    """Unsigned distance (mm) from points (N, 3) to the analytic surface, or None for a type
    without one. Open surfaces are taken unclipped (infinite plane, cylinder, saddle)."""
    t = spec.get("type")
    if t == "sphere":
        return np.abs(np.linalg.norm(pts - np.asarray(spec["center"]), axis=1) - spec["radius"])
    if t == "plane":
        n = np.asarray(spec["normal"], float)
        return np.abs((pts - np.asarray(spec["point"])) @ (n / np.linalg.norm(n)))
    if t in SHAPES:
        return np.abs(shape_from_spec(spec).signed_distance(np.asarray(pts, float)))
    return None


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


# ====================================================================== T0 shapes
def _unit(v) -> np.ndarray:
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


def _perp_frame(axis) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Orthonormal (e1, e2, a) with a the unit axis."""
    a = _unit(axis)
    ref = np.eye(3)[np.argmin(np.abs(a))]
    e1 = _unit(ref - (ref @ a) * a)
    return e1, np.cross(a, e1), a


def _box(domain) -> tuple[np.ndarray, np.ndarray]:
    if domain is None:
        raise ValueError("this quantity needs a domain {'lo', 'hi'}")
    return np.asarray(domain["lo"], float), np.asarray(domain["hi"], float)


def _coord_axis(v, what: str) -> int:
    k = int(np.argmax(np.abs(v)))
    if abs(abs(v[k]) - 1) > 1e-12:
        raise ValueError(f"{what} must be parallel to a coordinate axis for clipping to the box")
    return k


def _gauss_rect(fn, lo2, hi2, n: int = 256) -> float:
    """Tensor Gauss-Legendre quadrature of fn(s, t) over [lo2[0], hi2[0]] x [lo2[1], hi2[1]]."""
    x, w = np.polynomial.legendre.leggauss(n)
    s = lo2[0] + (x + 1) * (hi2[0] - lo2[0]) / 2
    t = lo2[1] + (x + 1) * (hi2[1] - lo2[1]) / 2
    S, T = np.meshgrid(s, t, indexing="ij")
    W = np.outer(w, w) * (hi2[0] - lo2[0]) * (hi2[1] - lo2[1]) / 4
    return float((fn(S, T) * W).sum())


class Shape:
    """Closed-form two-grain boundary. Subclasses fill the geometric quantities."""
    closed = True

    def __init__(self, spec: dict, domain: dict | None = None):
        self.spec = spec
        self.domain = domain
        if "inside" in spec:
            self.lab_in, self.lab_out = int(spec["inside"]), int(spec["outside"])
        else:
            self.lab_in, self.lab_out = int(spec["below"]), int(spec["above"])
        self.face_sign = 1.0 if self.lab_in < self.lab_out else -1.0
        self.pair = (min(self.lab_in, self.lab_out), max(self.lab_in, self.lab_out))

    def inside(self, p: np.ndarray) -> np.ndarray:
        return self.signed_distance(p) < 0

    def signed_distance(self, p: np.ndarray) -> np.ndarray:   # negative inside
        raise NotImplementedError

    def normal(self, p: np.ndarray) -> np.ndarray:            # outward unit normal
        raise NotImplementedError

    def kappa(self, p: np.ndarray) -> np.ndarray:             # geometric k1 + k2
        raise NotImplementedError

    def area(self) -> float:
        raise NotImplementedError

    def volume(self) -> float:                                # of the inside grain
        raise NotImplementedError

    def mean_kappa(self) -> float:                            # area-weighted, geometric
        raise NotImplementedError

    def mesh(self, edge: float) -> tuple[np.ndarray, np.ndarray]:
        """Fine mesh with mean edge at most about `edge`, oriented along the outward normal."""
        V, F = self._mesh(edge)
        return V, mg.orient(V, F, self.normal)

    def _mesh(self, edge):
        raise NotImplementedError


class Sphere(Shape):
    def __init__(self, spec, domain=None):
        super().__init__(spec, domain)
        self.c = np.asarray(spec["center"], float)
        self.R = float(spec["radius"])

    def inside(self, p):
        return ((p - self.c) ** 2).sum(-1) < self.R ** 2

    def signed_distance(self, p):
        return np.linalg.norm(p - self.c, axis=-1) - self.R

    def normal(self, p):
        q = p - self.c
        return q / np.linalg.norm(q, axis=-1, keepdims=True)

    def kappa(self, p):
        return np.full(len(p), -2.0 / self.R)

    def area(self):
        return 4 * np.pi * self.R ** 2

    def volume(self):
        return 4 / 3 * np.pi * self.R ** 3

    def mean_kappa(self):
        return -2.0 / self.R

    def _mesh(self, edge):
        V, F = mg.geodesic_sphere(self.R, edge)
        return V + self.c, F


class Cylinder(Shape):
    closed = False

    def __init__(self, spec, domain=None):
        super().__init__(spec, domain)
        self.p0 = np.asarray(spec["point"], float)
        self.a = _unit(spec["axis"])
        self.R = float(spec["radius"])

    def _radial(self, p):
        q = p - self.p0
        return q - np.outer(q @ self.a, self.a)

    def signed_distance(self, p):
        return np.linalg.norm(self._radial(p), axis=-1) - self.R

    def normal(self, p):
        q = self._radial(p)
        return q / np.linalg.norm(q, axis=-1, keepdims=True)

    def kappa(self, p):
        return np.full(len(p), -1.0 / self.R)

    def _length(self):
        lo, hi = _box(self.domain)
        k = _coord_axis(self.a, "cylinder axis")
        others = [m for m in range(3) if m != k]
        if np.any(self.p0[others] - self.R < lo[others]) or \
                np.any(self.p0[others] + self.R > hi[others]):
            raise ValueError("cylinder must lie inside the box across its axis")
        return k, lo, hi, float(hi[k] - lo[k])

    def area(self):
        return 2 * np.pi * self.R * self._length()[3]

    def volume(self):
        return np.pi * self.R ** 2 * self._length()[3]

    def mean_kappa(self):
        return -1.0 / self.R

    def _mesh(self, edge):
        k, lo, hi, L = self._length()
        nth = int(np.ceil(2 * np.pi * self.R / edge))
        nax = int(np.ceil(L / edge)) + 1
        th = 2 * np.pi * np.arange(nth) / nth
        s = np.linspace(lo[k], hi[k], nax)
        e1, e2, a = _perp_frame(self.a)
        base = self.p0 - (self.p0 @ a) * a           # axis point with axial coordinate 0
        ring = self.R * (np.cos(th)[:, None] * e1 + np.sin(th)[:, None] * e2)
        V = (base + ring[:, None, :] + s[None, :, None] * a * np.sign(a[k])).reshape(-1, 3)
        return V, mg.grid_triangles(nth, nax, periodic_u=True)


class Plane(Shape):
    closed = False

    def __init__(self, spec, domain=None):
        super().__init__(spec, domain)
        self.p0 = np.asarray(spec["point"], float)
        self.n = _unit(spec["normal"])

    def inside(self, p):
        return (p - self.p0) @ self.n < 0

    def signed_distance(self, p):
        return (p - self.p0) @ self.n

    def normal(self, p):
        return np.broadcast_to(self.n, np.shape(p)).copy()

    def kappa(self, p):
        return np.zeros(len(p))

    def polygon(self) -> np.ndarray:
        """Section of the plane with the box, vertices in boundary order."""
        lo, hi = _box(self.domain)
        corners = np.array([[lo[0] if b & 4 else hi[0], lo[1] if b & 2 else hi[1],
                             lo[2] if b & 1 else hi[2]] for b in range(8)])
        d = (corners - self.p0) @ self.n
        pts = []
        for u in range(8):
            for w in range(u + 1, 8):
                if bin(u ^ w).count("1") == 1 and d[u] * d[w] < 0:
                    t = d[u] / (d[u] - d[w])
                    pts.append(corners[u] + t * (corners[w] - corners[u]))
        pts = np.array(pts)
        c = pts.mean(0)
        e1, e2, _ = _perp_frame(self.n)
        ang = np.arctan2((pts - c) @ e2, (pts - c) @ e1)
        return pts[np.argsort(ang)]

    def area(self):
        P = self.polygon()
        c = P.mean(0)
        return float(0.5 * np.linalg.norm(np.cross(P - c, np.roll(P, -1, 0) - c), axis=1).sum())

    def volume(self):
        from scipy.spatial import ConvexHull
        lo, hi = _box(self.domain)
        corners = np.array([[z, y, x] for z in (lo[0], hi[0]) for y in (lo[1], hi[1])
                            for x in (lo[2], hi[2])])
        below = corners[(corners - self.p0) @ self.n < 0]
        return float(ConvexHull(np.concatenate([below, self.polygon()])).volume)

    def mean_kappa(self):
        return 0.0

    def _mesh(self, edge):
        return mg.polygon_mesh(self.polygon(), edge)


class Torus(Shape):
    def __init__(self, spec, domain=None):
        super().__init__(spec, domain)
        self.c = np.asarray(spec["center"], float)
        self.a = _unit(spec["axis"])
        self.R, self.r = float(spec["R"]), float(spec["r"])

    def _parts(self, p):
        q = p - self.c
        h = q @ self.a
        rv = q - np.outer(h, self.a)
        rho = np.linalg.norm(rv, axis=-1)
        return h, rv, rho, np.hypot(rho - self.R, h)

    def signed_distance(self, p):
        return self._parts(p)[3] - self.r

    def normal(self, p):
        h, rv, rho, d = self._parts(p)
        n = ((rho - self.R) / rho)[:, None] * rv + h[:, None] * self.a
        return n / d[:, None]

    def kappa(self, p):
        h, rv, rho, d = self._parts(p)
        cth = (rho - self.R) / d
        return -(1 / self.r + cth / (self.R + self.r * cth))

    def area(self):
        return 4 * np.pi ** 2 * self.R * self.r

    def volume(self):
        return 2 * np.pi ** 2 * self.R * self.r ** 2

    def mean_kappa(self):
        return -1.0 / self.r                 # integral of kappa dA is -4 pi^2 R

    def _mesh(self, edge):
        nphi = int(np.ceil(2 * np.pi * (self.R + self.r) / edge))
        nth = int(np.ceil(2 * np.pi * self.r / edge))
        phi = 2 * np.pi * np.arange(nphi) / nphi
        th = 2 * np.pi * np.arange(nth) / nth
        e1, e2, a = _perp_frame(self.a)
        P, T = np.meshgrid(phi, th, indexing="ij")
        rad = (self.R + self.r * np.cos(T))[..., None]
        dirn = np.cos(P)[..., None] * e1 + np.sin(P)[..., None] * e2
        V = (self.c + rad * dirn + (self.r * np.sin(T))[..., None] * a).reshape(-1, 3)
        return V, mg.grid_triangles(nphi, nth, periodic_u=True, periodic_v=True)


class Saddle(Shape):
    closed = False

    def __init__(self, spec, domain=None):
        super().__init__(spec, domain)
        self.p0 = np.asarray(spec["point"], float)
        self.e3 = _unit(spec["axis"])
        d = np.asarray(spec["dir"], float)
        self.e1 = _unit(d - (d @ self.e3) * self.e3)
        self.e2 = np.cross(self.e3, self.e1)
        self.a = float(spec["a"])

    def _local(self, p):
        q = p - self.p0
        return q @ self.e1, q @ self.e2, q @ self.e3

    def f(self, u, w):
        return (u ** 2 - w ** 2) / (2 * self.a)

    def inside(self, p):
        u, w, z = self._local(p)
        return z < self.f(u, w)

    def project(self, p, iters: int = 40):
        """Closest surface point parameters (u, w) by Newton iteration from (u, w) of p."""
        qu, qw, qz = self._local(p)
        u, w = qu.copy(), qw.copy()
        a = self.a
        for _ in range(iters):
            f = self.f(u, w)
            fu, fw = u / a, -w / a
            r = f - qz
            gu = (u - qu) + r * fu
            gw = (w - qw) + r * fw
            huu = 1 + fu ** 2 + r / a
            hww = 1 + fw ** 2 - r / a
            huw = fu * fw
            det = huu * hww - huw ** 2
            du = (hww * gu - huw * gw) / det
            dw = (huu * gw - huw * gu) / det
            u, w = u - du, w - dw
            if max(np.abs(du).max(initial=0), np.abs(dw).max(initial=0)) < 1e-15:
                break
        return u, w, qu, qw, qz

    def signed_distance(self, p):
        u, w, qu, qw, qz = self.project(p)
        d = np.sqrt((u - qu) ** 2 + (w - qw) ** 2 + (self.f(u, w) - qz) ** 2)
        return np.where(qz < self.f(qu, qw), -d, d)

    def normal(self, p):
        u, w, _ = self._local(p)
        fu, fw = u / self.a, -w / self.a
        n = -fu[:, None] * self.e1 - fw[:, None] * self.e2 + self.e3
        return n / np.sqrt(1 + fu ** 2 + fw ** 2)[:, None]

    def _kappa_uw(self, u, w):
        a = self.a
        W = np.sqrt(1 + (u ** 2 + w ** 2) / a ** 2)
        return (w ** 2 - u ** 2) / (a ** 3 * W ** 3)

    def kappa(self, p):
        """Exact at the surface point above or below p along e3 (vertical projection)."""
        u, w, _ = self._local(p)
        return self._kappa_uw(u, w)

    def _rect(self):
        lo, hi = _box(self.domain)
        k = _coord_axis(self.e3, "saddle axis")
        if self.e3[k] < 0:
            raise ValueError("saddle axis must point along +z, +y or +x")
        o = [m for m in range(3) if m != k]
        return k, o, lo, hi

    def _uw_of(self, o, s, t):
        """Local (u, w) at in-plane box coordinates (s, t) along axes o."""
        q0, q1 = s - self.p0[o[0]], t - self.p0[o[1]]
        return (q0 * self.e1[o[0]] + q1 * self.e1[o[1]], q0 * self.e2[o[0]] + q1 * self.e2[o[1]])

    def area(self):
        k, o, lo, hi = self._rect()
        a = self.a
        return _gauss_rect(lambda s, t: np.sqrt(1 + ((s - self.p0[o[0]]) ** 2
                                                    + (t - self.p0[o[1]]) ** 2) / a ** 2),
                           lo[o], hi[o])

    def volume(self):
        k, o, lo, hi = self._rect()
        return _gauss_rect(lambda s, t: self.p0[k] + self.f(*self._uw_of(o, s, t)) - lo[k],
                           lo[o], hi[o], n=8)

    def mean_kappa(self):
        k, o, lo, hi = self._rect()
        a = self.a

        def wk(s, t):
            u, w = self._uw_of(o, s, t)
            return self._kappa_uw(u, w) * np.sqrt(1 + (u ** 2 + w ** 2) / a ** 2)
        return _gauss_rect(wk, lo[o], hi[o]) / self.area()

    def height_range(self) -> tuple[float, float]:
        k, o, lo, hi = self._rect()
        s, t = np.meshgrid(np.linspace(lo[o[0]], hi[o[0]], 201),
                           np.linspace(lo[o[1]], hi[o[1]], 201), indexing="ij")
        z = self.p0[k] + self.f(*self._uw_of(o, s, t))
        return float(z.min()), float(z.max())

    def _mesh(self, edge):
        k, o, lo, hi = self._rect()
        zmin, zmax = self.height_range()
        if zmin <= lo[k] or zmax >= hi[k]:
            raise ValueError("saddle leaves the box through its top or bottom")
        n0 = int(np.ceil((hi[o[0]] - lo[o[0]]) / edge)) + 1
        n1 = int(np.ceil((hi[o[1]] - lo[o[1]]) / edge)) + 1
        s, t = np.meshgrid(np.linspace(lo[o[0]], hi[o[0]], n0),
                           np.linspace(lo[o[1]], hi[o[1]], n1), indexing="ij")
        V = np.zeros((n0 * n1, 3))
        V[:, o[0]], V[:, o[1]] = s.ravel(), t.ravel()
        V[:, k] = self.p0[k] + self.f(*self._uw_of(o, s.ravel(), t.ravel()))
        return V, mg.grid_triangles(n0, n1)


SHAPES = {"sphere": Sphere, "cylinder": Cylinder, "plane": Plane, "torus": Torus,
          "saddle": Saddle}


def shape_from_spec(spec: dict, domain: dict | None = None) -> Shape:
    try:
        return SHAPES[spec["type"]](spec, domain)
    except KeyError:
        raise ValueError(f"unknown analytic type {spec.get('type')!r}") from None
