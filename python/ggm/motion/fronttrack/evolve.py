"""Time stepping of a Network and the per-snapshot record.

Explicit midpoint (RK2) steps far below the snapshot interval, each followed by a tangential
relaxation that keeps triangle quality without touching the connectivity. Bookkeeping per
step, all on the moving mesh:

- displacement per triangle and per face: the time integral of the normal velocity
  (per face: of the area-weighted mean normal velocity), so a sphere reports exactly its
  change of radius, as the I0 analytic states do;
- swept volume per face: exact for the piecewise-linear motion of every triangle, including
  the relaxation, so grain volume = initial mesh volume + swept volume is the volume enclosed
  by the mesh and the walls at every time.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .network import Network, cross


@dataclass
class Snapshot:
    index: int
    time: float
    X: np.ndarray
    U: np.ndarray                     # vertex velocities
    tri_velocity: np.ndarray
    tri_curvature: np.ndarray
    tri_displacement: np.ndarray      # since the previous snapshot (NaN for the first)
    face_area: np.ndarray
    face_velocity: np.ndarray
    face_curvature: np.ndarray
    face_displacement: np.ndarray
    face_swept: np.ndarray            # swept volume since the previous snapshot, mm^3
    face_plane: np.ndarray
    grain_volume: np.ndarray          # aligned with Network.grain_ids
    grain_rate: np.ndarray
    dt: float | None = None
    steps: int = 0
    info: dict = field(default_factory=dict)


def swept_volume(net: Network, X0: np.ndarray, X1: np.ndarray) -> np.ndarray:
    """Signed volume each triangle sweeps moving linearly from X0 to X1 (positive along the
    face normal). The flux of a linear velocity through a triangle is its mean velocity dotted
    with the area vector, and the area vector is quadratic in time: Simpson is exact."""
    p0, p1 = X0[net.tris], X1[net.tris]
    pm = 0.5 * (p0 + p1)
    d = (p1 - p0).mean(1)

    def nvec(p):
        return 0.5 * cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0])
    return np.einsum("ij,ij->i", d, (nvec(p0) + 4 * nvec(pm) + nvec(p1)) / 6.0)


def _face_sum(net: Network, x: np.ndarray) -> np.ndarray:
    return np.bincount(net.tri_face, x, len(net.pairs))


def _tri_fields(net: Network, X: np.ndarray, U: np.ndarray, geo):
    nh = geo.N / geo.area[:, None]
    tv = np.einsum("ij,ij->i", U[net.tris].mean(1), nh)
    kc = np.where(net.is_plain_corner, net.corner_curvature(geo), np.nan)
    k3 = kc[net.tc]
    ok = np.isfinite(k3)
    cnt = ok.sum(1)
    tk = np.where(cnt > 0, np.where(ok, k3, 0.0).sum(1) / np.maximum(cnt, 1), np.nan)
    return tv, tk


def _snapshot(net, index, t, X, tri_disp, face_disp, face_swept, vol, dt, steps) -> Snapshot:
    geo = net.geometry(X)
    U = net.velocity(X, t, geo)
    tv, tk = _tri_fields(net, X, U, geo)
    fa = _face_sum(net, geo.area)
    fv = _face_sum(net, geo.area * tv) / fa
    okk = np.isfinite(tk)
    fk = _face_sum(net, np.where(okk, geo.area * tk, 0.0)) / np.maximum(
        _face_sum(net, np.where(okk, geo.area, 0.0)), 1e-300)
    fk[_face_sum(net, okk.astype(float)) == 0] = np.nan
    tk = np.where(okk, tk, fk[net.tri_face])          # triangles with no plain vertex
    plane = np.stack([_face_sum(net, geo.N[:, k]) for k in range(3)], 1)
    plane /= np.linalg.norm(plane, axis=1, keepdims=True)
    rate = np.zeros(len(net.grain_ids))
    gi = np.searchsorted(net.grain_ids, net.pairs)
    np.add.at(rate, gi[:, 0], fa * fv)
    np.add.at(rate, gi[:, 1], -fa * fv)
    return Snapshot(index=index, time=t, X=X.copy(), U=U, tri_velocity=tv, tri_curvature=tk,
                    tri_displacement=tri_disp.copy(), face_area=fa, face_velocity=fv,
                    face_curvature=fk, face_displacement=face_disp.copy(),
                    face_swept=face_swept.copy(), face_plane=plane, grain_volume=vol.copy(),
                    grain_rate=rate, dt=dt, steps=steps,
                    info=dict(min_quality=float(net.quality(X).min()),
                              min_altitude_mm=net.min_altitude(X)))


def run(net: Network, times, *, cfl_curv: float = 0.2, cfl_adv: float = 0.1,
        min_substeps: int = 20, smooth_lam: float = 0.4, smooth_iters: int = 4,
        relax_ref: tuple | None = (0.2, 0.1, 20), max_steps: int = 200000) -> list[Snapshot]:
    """Evolve `net` (its X is updated in place) and return a Snapshot at each time in `times`.

    Step size: the smallest of cfl_curv * a^2 / max(M gamma) (a = smallest triangle
    altitude; explicit curvature flow), cfl_adv * a / max |u|, and interval / min_substeps.

    Tangential relaxation acts per unit of time, not per step: a step of length dt applies
    `smooth_lam * min(1, dt / dt_ref)`, dt_ref being the step the controls `relax_ref`
    (cfl_curv, cfl_adv, min_substeps; the defaults) would take at that moment. A run with
    the default controls relaxes fully at every step; a run with smaller steps relaxes the
    same amount per unit of time, so the mesh does not depend on the number of steps and
    the results converge in the time step (T1v). `relax_ref=None` relaxes fully always.
    """
    times = np.asarray(times, float)
    T, F = len(net.tris), len(net.pairs)
    gi = np.searchsorted(net.grain_ids, net.pairs)
    vol = np.array([net.volume0.get(int(g), np.nan) for g in net.grain_ids], float)
    kmax = float((net.face_M * net.face_gamma).max())
    X, t = net.X, float(times[0])
    nan_t, nan_f = np.full(T, np.nan), np.full(F, np.nan)
    snaps = [_snapshot(net, 0, t, X, nan_t, nan_f, nan_f, vol, None, 0)]
    total = 0
    geo = net.geometry(X)
    a = net.min_altitude(X)
    for k, t_end in enumerate(times[1:], start=1):
        t0 = t
        tri_disp, face_disp, face_swept = np.zeros(T), np.zeros(F), np.zeros(F)
        steps = 0
        while t < t_end - 1e-12 * max(1.0, abs(t_end)):
            U1 = net.velocity(X, t, geo)
            if total % 10 == 0:
                a = net.min_altitude(X)
            dt = (t_end - t0) / min_substeps
            if kmax > 0:
                dt = min(dt, cfl_curv * a * a / kmax)
            umax = float(np.sqrt((U1 ** 2).sum(1).max()))
            if umax > 0:
                dt = min(dt, cfl_adv * a / umax)
            dt = min(dt, t_end - t)       # clamp first: a short last step relaxes less
            th = 1.0
            if relax_ref is not None:
                ref = (t_end - t0) / relax_ref[2]
                if kmax > 0:
                    ref = min(ref, relax_ref[0] * a * a / kmax)
                if umax > 0:
                    ref = min(ref, relax_ref[1] * a / umax)
                th = min(1.0, dt / ref)
            Xm = X + 0.5 * dt * U1
            gm = net.geometry(Xm)
            U2 = net.velocity(Xm, t + 0.5 * dt, gm)
            tv = np.einsum("ij,ij->i", U2[net.tris].mean(1), gm.N / gm.area[:, None])
            tri_disp += dt * tv
            face_disp += dt * _face_sum(net, gm.area * tv) / _face_sum(net, gm.area)
            Xn = X + dt * U2
            if smooth_iters:
                Xn = net.smooth(Xn, smooth_lam * th, smooth_iters, gm.nc[net.plain_c])
            gn = net.geometry(Xn)
            ph = 0.5 * (X + Xn)[net.tris]
            nh = 0.5 * cross(ph[:, 1] - ph[:, 0], ph[:, 2] - ph[:, 0])
            sv = _face_sum(net, np.einsum("ij,ij->i", (Xn - X)[net.tris].mean(1),
                                          (geo.N + 4 * nh + gn.N) / 6.0))
            face_swept += sv
            np.add.at(vol, gi[:, 0], sv)
            np.add.at(vol, gi[:, 1], -sv)
            X, geo = Xn, gn
            t += dt
            steps += 1
            total += 1
            if not np.isfinite(X).all():
                raise FloatingPointError(f"{net.name}: non-finite coordinates at t = {t}")
            if total > max_steps:
                raise RuntimeError(f"{net.name}: more than {max_steps} steps")
        t = float(t_end)
        net.X = X
        snaps.append(_snapshot(net, k, t, X, tri_disp, face_disp, face_swept, vol,
                               float(t_end - t0), steps))
    return snaps
