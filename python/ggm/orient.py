"""Orientation helpers: Bunge Euler -> quaternion, cubic-symmetry misorientation.

Convention: g = passive rotation (sample -> crystal), g = Rz(phi2) Rx(Phi) Rz(phi1).
IceNine builds the active matrix U = g^T from the same angles, so misorientation
angles agree. Misorientation between g1 and g2 is min over crystal symmetry S of
angle(S g2 g1^T).
"""
from __future__ import annotations

import itertools

import numpy as np


def euler_to_quat(euler_deg: np.ndarray) -> np.ndarray:
    """Bunge (phi1, Phi, phi2) in degrees -> unit quaternion (w, x, y, z) of g (passive)."""
    e = np.radians(np.asarray(euler_deg, dtype=float))
    p1, P, p2 = e[..., 0], e[..., 1], e[..., 2]
    c, s = np.cos(P / 2), np.sin(P / 2)
    sp, dp = (p1 + p2) / 2, (p1 - p2) / 2
    # Bunge passive quaternion (Rowenhorst et al. 2015, P = +1): conjugate of the active one
    q = np.stack([c * np.cos(sp), -s * np.cos(dp), -s * np.sin(dp), -c * np.sin(sp)], -1)
    q = q * np.where(q[..., :1] < 0, -1.0, 1.0)
    return q


def quat_mul(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    aw, ax, ay, az = np.moveaxis(a, -1, 0)
    bw, bx, by, bz = np.moveaxis(b, -1, 0)
    return np.stack([
        aw * bw - ax * bx - ay * by - az * bz,
        aw * bx + ax * bw + ay * bz - az * by,
        aw * by - ax * bz + ay * bw + az * bx,
        aw * bz + ax * by - ay * bx + az * bw,
    ], -1)


def quat_conj(q: np.ndarray) -> np.ndarray:
    return q * np.array([1.0, -1.0, -1.0, -1.0])


def cubic_symmetry_quats() -> np.ndarray:
    """The 24 proper rotations of the cubic group as quaternions."""
    mats = []
    for perm in itertools.permutations(range(3)):
        for signs in itertools.product([1, -1], repeat=3):
            m = np.zeros((3, 3))
            for i, j in enumerate(perm):
                m[i, j] = signs[i]
            if np.isclose(np.linalg.det(m), 1.0):
                mats.append(m)
    return np.array([_mat_to_quat(m) for m in mats])


def _mat_to_quat(m: np.ndarray) -> np.ndarray:
    w = np.sqrt(max(0.0, 1 + m[0, 0] + m[1, 1] + m[2, 2])) / 2
    x = np.sqrt(max(0.0, 1 + m[0, 0] - m[1, 1] - m[2, 2])) / 2
    y = np.sqrt(max(0.0, 1 - m[0, 0] + m[1, 1] - m[2, 2])) / 2
    z = np.sqrt(max(0.0, 1 - m[0, 0] - m[1, 1] + m[2, 2])) / 2
    x = np.copysign(x, m[2, 1] - m[1, 2])
    y = np.copysign(y, m[0, 2] - m[2, 0])
    z = np.copysign(z, m[1, 0] - m[0, 1])
    q = np.array([w, x, y, z])
    return q / np.linalg.norm(q)


_CUBIC = cubic_symmetry_quats()


def misorientation_deg(q1: np.ndarray, q2: np.ndarray, sym: np.ndarray = _CUBIC) -> np.ndarray:
    """Cubic misorientation angle (degrees) between arrays of quaternions (..., 4)."""
    d = quat_mul(q2, quat_conj(q1))                 # g2 g1^T
    # |w| of S*d for each symmetry op S: w(S d) = S . d_conj-ish dot product
    # w component of quat_mul(S, d) = Sw*dw - Sx*dx - Sy*dy - Sz*dz
    sconj = sym * np.array([1.0, -1.0, -1.0, -1.0])
    w = np.abs(d @ sconj.T)                          # (..., 24)
    w = np.clip(w.max(-1), 0.0, 1.0)
    return np.degrees(2 * np.arccos(w))
