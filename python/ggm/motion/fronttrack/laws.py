"""Velocity laws per face (decision K4, D-20261130-N11).

A face (i, j), i < j, moves along its normal (from i to j) with speed

    v = M * gamma * kappa + c(x, n, t)

where kappa = k1 + k2 in the D-20261130-N23 sign convention. `M = 0` is a purely prescribed
face. `c` is a number or a callable taking points (n, 3), unit normals (n, 3) and the time,
and returning speeds (n,). Lengths in mm, time in the run's time unit.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Union

import numpy as np

Speed = Union[float, Callable[[np.ndarray, np.ndarray, float], np.ndarray]]


@dataclass
class FaceLaw:
    M: float = 0.0
    gamma: float = 0.0
    c: Speed = 0.0
    name: str = "constant"

    @property
    def curvature_driven(self) -> bool:
        return self.M > 0 and self.gamma > 0

    def describe(self) -> dict:
        d = dict(law=self.name, M=self.M, gamma=self.gamma)
        d["c"] = "callable" if callable(self.c) else float(self.c)
        return d


def constant(c: float) -> FaceLaw:
    """Constant normal speed c."""
    return FaceLaw(c=float(c), name="constant")


def spatial(fn: Callable[[np.ndarray, np.ndarray, float], np.ndarray]) -> FaceLaw:
    """Spatially varying normal speed fn(x, n, t)."""
    return FaceLaw(c=fn, name="spatial")


def curvature(M: float, gamma: float, c: Speed = 0.0) -> FaceLaw:
    """v = M gamma kappa + c; c is the constant extra driving force term (or a callable)."""
    return FaceLaw(M=float(M), gamma=float(gamma), c=c,
                   name="curvature" if (not callable(c) and c == 0) else "curvature+c")


def advect(field: Callable[[np.ndarray, float], np.ndarray], add: float = 0.0) -> FaceLaw:
    """v = w(x, t) . n + add, the normal speed of a surface carried by the vector field w.
    Every face of a network given the same field moves compatibly at its junctions, and the
    exact solution is the flow map of the initial network."""
    return FaceLaw(c=lambda x, n, t: np.einsum("ij,ij->i", field(x, t), n) + add,
                   name="advect")


def affine_field(A: np.ndarray, b: np.ndarray, center: np.ndarray):
    """w(x) = A (x - center) + b and its exact flow map x(t) = flow(x0, t)."""
    from scipy.linalg import expm
    A, b, center = np.asarray(A, float), np.asarray(b, float), np.asarray(center, float)
    aug = np.zeros((4, 4))
    aug[:3, :3] = A
    aug[:3, 3] = b - A @ center

    def field(x, t=0.0):
        return (x - center) @ A.T + b

    def flow(x0, t):
        m = expm(aug * t)
        return np.asarray(x0, float) @ m[:3, :3].T + m[:3, 3]
    return field, flow


def bump_field(A: np.ndarray, b: np.ndarray, center: np.ndarray, lo: np.ndarray,
               hi: np.ndarray):
    """w(x) = g(x) (A (x - center) + b) with g = prod_k sin^2(pi (x_k - lo_k) / (hi_k - lo_k)):
    an affine field (rotation, strain, drift) at the box centre that dies off smoothly to zero
    on the walls, so wall contact lines stay put and faces bend. Returns (field, flow), where
    flow(x0, t) integrates the field with RK4 (steps of 0.02 time units, error far below
    1e-6 of the displacement for the fields used here)."""
    A, b, center = np.asarray(A, float), np.asarray(b, float), np.asarray(center, float)
    lo, hi = np.asarray(lo, float), np.asarray(hi, float)

    def field(x, t=0.0):
        g = np.prod(np.sin(np.pi * (x - lo) / (hi - lo)) ** 2, axis=-1)
        return g[..., None] * ((x - center) @ A.T + b)

    def flow(x0, t, step=0.02):
        x = np.array(x0, float)
        n = max(1, int(np.ceil(abs(t) / step)))
        h = t / n
        for _ in range(n):
            k1 = field(x)
            k2 = field(x + 0.5 * h * k1)
            k3 = field(x + 0.5 * h * k2)
            k4 = field(x + h * k3)
            x = x + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
        return x
    return field, flow
