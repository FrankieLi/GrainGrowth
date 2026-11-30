"""Property model ("material"): boundary character -> reduced mobility M*gamma and energy gamma.

JSON schema (format "ggm-property-model", version 1); see groundtruth_format.md:

    {
      "format": "ggm-property-model", "version": 1, "name": "...",
      "units": {"M_gamma": "mm^2/min", "gamma": "J/m^2"},
      "classes": [
        {"name": "twin",
         "criterion": {"type": "axis_angle", "axis": [1, 1, 1], "angle_deg": 60, "tol_deg": 2},
         "M_gamma": {"mean": 1.0e-4, "scatter": 0.1, "dist": "lognormal"},
         "gamma": {"mean": 0.05, "scatter": 0.0}},
        {"name": "low_angle", "criterion": {"type": "angle_below", "angle_deg": 15}, ...}
      ],
      "background": {"name": "general", "M_gamma": {...}, "gamma": {...}}
    }

Classes are tried in order; the first whose criterion matches assigns the face. `scatter` is
the relative standard deviation (coefficient of variation). `dist` is "lognormal" (default,
mean and CV preserved exactly) or "normal" (clipped at zero). M is derived as M_gamma / gamma.
Criteria: "axis_angle" (Brandon-style deviation from a reference misorientation, under cubic
symmetry on both sides), "angle_below", "angle_above", "all".
"""
from __future__ import annotations

import itertools
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from scipy.spatial.transform import Rotation

from ..orient import quat_conj, quat_mul

FORMAT = "ggm-property-model"


def cubic_group() -> np.ndarray:
    """The 24 proper cubic rotations as unit quaternions (w, x, y, z).

    Built through scipy rather than ggm.orient.cubic_symmetry_quats, whose matrix-to-
    quaternion step returns wrong quaternions for three of the 180-degree rotations about
    <110> axes (decision D-20261130-N22)."""
    mats = []
    for perm in itertools.permutations(range(3)):
        for signs in itertools.product([1, -1], repeat=3):
            m = np.zeros((3, 3))
            m[range(3), perm] = signs
            if np.linalg.det(m) > 0:
                mats.append(m)
    q = Rotation.from_matrix(np.array(mats)).as_quat()          # (x, y, z, w)
    return np.concatenate([q[:, 3:], q[:, :3]], 1)


_CUBIC = cubic_group()


def axis_angle_quat(axis, angle_deg: float) -> np.ndarray:
    a = np.asarray(axis, float)
    a = a / np.linalg.norm(a)
    h = np.radians(angle_deg) / 2
    return np.concatenate([[np.cos(h)], np.sin(h) * a])


def disorientation(q1: np.ndarray, q2: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Cubic disorientation between passive orientations q1, q2 (..., 4).

    Returns (angle_deg, axis) with the axis in crystal coordinates, reduced to the standard
    triangle (0 <= a1 <= a2 <= a3 after sorting the absolute components).
    """
    d = quat_mul(q2, quat_conj(q1))                                   # (..., 4)
    # all S d S'; the angle depends only on the w component
    sd = quat_mul(_CUBIC[:, None, :], d[..., None, None, :])          # (..., 24, 1, 4)
    full = quat_mul(sd, _CUBIC[None, :, :])                           # (..., 24, 24, 4)
    flat = full.reshape(*full.shape[:-3], -1, 4)
    k = np.abs(flat[..., 0]).argmax(-1)
    best = np.take_along_axis(flat, k[..., None, None], -2)[..., 0, :]
    best = best * np.where(best[..., :1] < 0, -1.0, 1.0)
    w = np.clip(best[..., 0], 0.0, 1.0)
    angle = np.degrees(2 * np.arccos(w))
    v = best[..., 1:]
    n = np.linalg.norm(v, axis=-1, keepdims=True)
    axis = np.sort(np.abs(np.where(n > 1e-12, v / np.where(n > 0, n, 1), [0, 0, 1.0])), -1)
    return angle, axis


def deviation_from(q1: np.ndarray, q2: np.ndarray, ref: np.ndarray) -> np.ndarray:
    """Angle (deg) between the misorientation of (q1, q2) and a reference misorientation,
    minimised over cubic symmetry on both sides (and over the sign of the misorientation)."""
    d = quat_mul(q2, quat_conj(q1))
    out = None
    for r in (ref, quat_conj(ref)):
        sd = quat_mul(_CUBIC[:, None, :], d[..., None, None, :])
        full = quat_mul(quat_mul(sd, _CUBIC[None, :, :]), quat_conj(r))   # (S d S') r^-1
        w = np.abs(full[..., 0]).reshape(*full.shape[:-3], -1).max(-1)
        a = np.degrees(2 * np.arccos(np.clip(w, 0, 1)))
        out = a if out is None else np.minimum(out, a)
    return out


@dataclass
class PropertyModel:
    spec: dict

    @staticmethod
    def load(path: str | Path) -> "PropertyModel":
        return PropertyModel.from_dict(json.loads(Path(path).read_text()))

    @staticmethod
    def from_dict(spec: dict) -> "PropertyModel":
        if spec.get("format") != FORMAT:
            raise ValueError(f"not a {FORMAT} spec")
        for c in spec.get("classes", []) + [spec["background"]]:
            for key in ("M_gamma", "gamma"):
                d = c[key]
                if d["mean"] <= 0 or d.get("scatter", 0) < 0:
                    raise ValueError(f"class {c.get('name')}: {key} needs mean > 0, scatter >= 0")
        return PropertyModel(spec)

    @property
    def class_names(self) -> list[str]:
        return [c["name"] for c in self.spec.get("classes", [])] + [self.spec["background"]["name"]]

    def classify(self, q1: np.ndarray, q2: np.ndarray) -> np.ndarray:
        """Class index per face (len(classes) = background)."""
        q1 = np.atleast_2d(q1)
        q2 = np.atleast_2d(q2)
        classes = self.spec.get("classes", [])
        out = np.full(len(q1), len(classes), dtype=np.int64)
        angle, _ = disorientation(q1, q2)
        for k in range(len(classes) - 1, -1, -1):     # reverse so the first match wins
            c = classes[k]["criterion"]
            t = c["type"]
            if t == "axis_angle":
                m = deviation_from(q1, q2, axis_angle_quat(c["axis"], c["angle_deg"])) <= c["tol_deg"]
            elif t == "angle_below":
                m = angle < c["angle_deg"]
            elif t == "angle_above":
                m = angle >= c["angle_deg"]
            elif t == "all":
                m = np.ones(len(q1), bool)
            else:
                raise ValueError(f"unknown criterion {t!r}")
            out[m] = k
        return out

    def _params(self, k: int) -> dict:
        classes = self.spec.get("classes", [])
        return classes[k] if k < len(classes) else self.spec["background"]

    def sample(self, cls: np.ndarray, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
        """Draw (M_gamma, gamma) per face for the class indices `cls`. M = M_gamma / gamma."""
        cls = np.asarray(cls)
        mg = np.empty(len(cls))
        g = np.empty(len(cls))
        for k in np.unique(cls):
            sel = cls == k
            p = self._params(int(k))
            mg[sel] = _draw(p["M_gamma"], sel.sum(), rng)
            g[sel] = _draw(p["gamma"], sel.sum(), rng)
        return mg, g

    def assign(self, q1, q2, rng) -> dict:
        cls = self.classify(q1, q2)
        mg, g = self.sample(cls, rng)
        return dict(cls=cls, M_gamma=mg, gamma=g, M=mg / g)


def _draw(d: dict, n: int, rng: np.random.Generator) -> np.ndarray:
    mean, cv = float(d["mean"]), float(d.get("scatter", 0.0))
    if cv == 0:
        return np.full(n, mean)
    if d.get("dist", "lognormal") == "lognormal":
        s2 = np.log1p(cv ** 2)
        return rng.lognormal(np.log(mean) - s2 / 2, np.sqrt(s2), n)
    return np.clip(rng.normal(mean, cv * mean, n), 0, None)
