"""M1b exact calibration bed (T0 family): a spherical cap with a rim.

A sphere (centre c, radius R) cut by a plane (unit normal n, offset d from c): grain 1 is the
part of the ball below the plane ((x - c) . n < d), grain 2 the rest below the plane, grain 3
everything above. Faces: (1, 2) the spherical cap, kappa = -2 / R (D-N23: grain 1 inside,
1 < 2), area 2 pi R (R + d); (1, 3) the flat disc of radius sqrt(R^2 - d^2); (2, 3) the flat
plane outside the disc (clipped by the box). The cap has a true rim (triple line), so the
calibration covers faces whose curvature indicators must live with a third grain nearby.
Every quantity is closed form; the virtual experiment samples the label function directly.

Lengths in mm.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from ..groundtruth import FaceTable, GroundTruthState
from ..vexp import VirtualExperiment

UM = 1e-3
BOX = 160 * UM


def _unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


@dataclass
class CapSpec:
    R: float                 # mm
    d_over_R: float          # plane offset / R, in (-1, 1); cap area 2 pi R^2 (1 + d/R)
    center: tuple
    normal: tuple

    @property
    def d(self) -> float:
        return self.d_over_R * self.R

    def labels(self, p: np.ndarray) -> np.ndarray:
        c, n = np.asarray(self.center), _unit(self.normal)
        below = (p - c) @ n < self.d
        inside = ((p - c) ** 2).sum(-1) < self.R ** 2
        return np.where(below, np.where(inside, 1, 2), 3).astype(np.int32)

    def truth(self) -> dict:
        """{(i, j): (kappa 1/mm, area mm^2)} for the cap and the disc (the outer plane face is
        flat too, its area depends on the box and is not needed)."""
        rho2 = self.R ** 2 - self.d ** 2
        return {(1, 2): (-2.0 / self.R, 2 * np.pi * self.R * (self.R + self.d)),
                (1, 3): (0.0, np.pi * rho2),
                (2, 3): (0.0, np.nan)}


def random_spec(R: float, d_over_R: float, rng: np.random.Generator) -> CapSpec:
    c = np.full(3, BOX / 2) + rng.uniform(-0.5, 0.5, 3) * 4 * UM
    n = _unit(rng.normal(size=3))
    return CapSpec(R=R, d_over_R=d_over_R, center=tuple(c), normal=tuple(n))


@dataclass
class CapExperiment(VirtualExperiment):
    """Virtual experiment that samples a CapSpec's label function."""
    spec: CapSpec | None = field(default=None)

    def source(self, state):          # noqa: D102 (instance method on purpose)
        return self.spec.labels


def cap_state(spec: CapSpec) -> GroundTruthState:
    """A minimal groundtruth header (domain, time) for the experiment; faces are in
    `spec.truth()`."""
    fp = np.array([[1, 2], [1, 3], [2, 3]])
    f = FaceTable.empty_like_pairs(fp)
    tr = spec.truth()
    for q, p in enumerate(map(tuple, fp.tolist())):
        f.curvature[q], f.area[q] = tr[p]
    return GroundTruthState(state_id="cap", time=0.0, faces=f,
                            domain={"lo": [0.0, 0.0, 0.0], "hi": [BOX] * 3})


def measure_cap(spec: CapSpec, h: float, shift, seed: int = 0):  # noqa: D103
    st = cap_state(spec)
    g = VirtualExperiment.covering(st.domain["lo"], st.domain["hi"], h)
    ve = CapExperiment(spacing=g.spacing, origin=g.origin, shape=g.shape, sampling="centre",
                       rigid_shift=tuple(shift), seed=seed, spec=spec)
    return ve.run(st)


# ---------------------------------------------------------------------- double bubble
@dataclass
class BubbleSpec:
    """Standard double bubble (all three faces spherical caps meeting at 120 degrees along one
    circle). Grain 1 is the smaller bubble (radius r1), grain 2 the larger (r2 >= r1), grain 3
    the outside. Centre distance D^2 = r1^2 + r2^2 - r1 r2; the separating cap has radius
    r3 = r1 r2 / (r2 - r1) (a plane when r1 = r2) and bulges into the larger bubble.
    D-N23 signs: kappa(1, 3) = -2 / r1, kappa(2, 3) = -2 / r2, kappa(1, 2) = -2 / r3."""
    r1: float
    ratio: float             # r2 / r1 >= 1
    center: tuple            # centre of bubble 1
    axis: tuple              # unit vector from bubble 1 to bubble 2

    @property
    def r2(self) -> float:
        return self.r1 * self.ratio

    def _geom(self):
        r1, r2 = self.r1, self.r2
        D = np.sqrt(r1 ** 2 + r2 ** 2 - r1 * r2)
        x = (D ** 2 + r1 ** 2 - r2 ** 2) / (2 * D)       # junction plane, from centre 1
        rho = np.sqrt(r1 ** 2 - x ** 2)
        r3 = np.inf if np.isclose(r1, r2) else r1 * r2 / (r2 - r1)
        s3 = -np.inf if not np.isfinite(r3) else x - np.sqrt(r3 ** 2 - rho ** 2)
        return D, x, rho, r3, s3

    def labels(self, p: np.ndarray) -> np.ndarray:
        D, x, rho, r3, s3 = self._geom()
        c1, u = np.asarray(self.center), _unit(self.axis)
        c2 = c1 + D * u
        in1 = ((p - c1) ** 2).sum(-1) < self.r1 ** 2
        in2 = ((p - c2) ** 2).sum(-1) < self.r2 ** 2
        if np.isfinite(r3):
            side1 = ((p - (c1 + s3 * u)) ** 2).sum(-1) < r3 ** 2
        else:
            side1 = (p - c1) @ u < x
        U = in1 | in2
        return np.where(U, np.where(side1, 1, 2), 3).astype(np.int32)

    def truth(self) -> dict:
        D, x, rho, r3, s3 = self._geom()
        r1, r2 = self.r1, self.r2
        h3 = 0.0 if not np.isfinite(r3) else r3 - np.sqrt(r3 ** 2 - rho ** 2)
        a12 = np.pi * rho ** 2 if not np.isfinite(r3) else 2 * np.pi * r3 * h3
        return {(1, 3): (-2.0 / r1, 2 * np.pi * r1 * (r1 + x)),
                (2, 3): (-2.0 / r2, 2 * np.pi * r2 * (r2 + (D - x))),
                (1, 2): (0.0 if not np.isfinite(r3) else -2.0 / r3, a12)}


BUBBLE_BOX = 320 * UM


def random_bubble(r1: float, ratio: float, rng: np.random.Generator) -> BubbleSpec:
    u = _unit(rng.normal(size=3))
    r2 = r1 * ratio
    D = np.sqrt(r1 ** 2 + r2 ** 2 - r1 * r2)
    mid = np.full(3, BUBBLE_BOX / 2) + rng.uniform(-0.5, 0.5, 3) * 4 * UM
    c1 = mid - u * (D + r2 - r1) / 2
    return BubbleSpec(r1=r1, ratio=ratio, center=tuple(c1), axis=tuple(u))


def measure_spec(spec, h: float, shift, box: float, seed: int = 0):
    """Virtual experiment (centre sampling, rigid sub-voxel shift) of any spec with a
    `labels` method, on the cube [0, box]^3."""
    st = GroundTruthState(state_id="exact", time=0.0,
                          faces=FaceTable.empty_like_pairs(np.zeros((0, 2))),
                          domain={"lo": [0.0, 0.0, 0.0], "hi": [box] * 3})
    g = VirtualExperiment.covering(st.domain["lo"], st.domain["hi"], h)
    ve = CapExperiment(spacing=g.spacing, origin=g.origin, shape=g.shape, sampling="centre",
                       rigid_shift=tuple(shift), seed=seed, spec=spec)
    return ve.run(st)
