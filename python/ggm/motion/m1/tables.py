"""M1 tables: estimator outputs of one placement joined to the groundtruth, one row per
face interval (survivors), per vanished face (survival rows) and per patch interval.

Units in the tables: um, min, 1/um (velocities um/min, M gamma um^2/min).
"""
from __future__ import annotations

import numpy as np

UM = 1e-3


def _lut(pairs, *vals):
    return {(int(a), int(b)): tuple(v[q] for v in vals) for q, (a, b) in enumerate(pairs)}


def face_rows(meas: dict, states, curv_r: float = 2.0) -> list[dict]:
    """Survivor rows: faces present in the measured volumes at k - 1 and k (D1 and mesh
    both give a displacement), with D3 off r curvature at both states (NaN where the face has
    no valid point), the mesh interior companion, and the truth."""
    rows = []
    S = meas["states"]
    for iv in meas["intervals"]:
        k = iv["k"]
        s0, s1 = S[k - 1], S[k]
        d3a = _lut(s0["d3_pair"], s0["d3_kappa"][curv_r], s0["d3_nvalid"][curv_r])
        d3b = _lut(s1["d3_pair"], s1["d3_kappa"][curv_r], s1["d3_nvalid"][curv_r])
        cls1 = _lut(s1["d3_pair"], s1["d3_cls"])
        msh0 = _lut(s0.get("mesh_pair", np.zeros((0, 2))), s0.get("mesh_kappa", []),
                    s0.get("mesh_nin", []))
        msh1 = _lut(s1.get("mesh_pair", np.zeros((0, 2))), s1.get("mesh_kappa", []),
                    s1.get("mesh_nin", []))
        mesh = _lut(iv.get("mesh_pair", np.zeros((0, 2))), iv.get("mesh_disp", []))
        t0, t1 = states[k - 1].faces, states[k].faces
        tr0 = _lut(t0.pair, t0.velocity, t0.curvature, t0.area)
        tr1 = _lut(t1.pair, t1.velocity, t1.curvature, t1.area, t1.displacement,
                   t1.M * t1.gamma, t1.cls)
        dt = iv["dt"]
        for q, (a, b) in enumerate(iv["d1_pair"]):
            p = (int(a), int(b))
            if p not in d3a or p not in d3b:      # not present in both measured states
                continue
            k0, n0 = d3a[p]
            k1, n1 = d3b[p]
            m0 = msh0.get(p, (np.nan, 0))
            m1 = msh1.get(p, (np.nan, 0))
            T0 = tr0.get(p, (np.nan,) * 3)
            T1 = tr1.get(p, (np.nan,) * 7)
            rows.append(dict(
                k=k, i=p[0], j=p[1], cls=int(cls1[p][0]), dt=dt,
                d_d1=iv["d1_disp"][q] / UM, d_mesh=mesh.get(p, (np.nan,))[0] / UM,
                area=iv["d1_area"][q] / UM ** 2,
                kap0=k0 * UM, kap1=k1 * UM, n0=int(n0), n1=int(n1),
                mk0=m0[0] * UM, mk1=m1[0] * UM, mn0=int(m0[1]), mn1=int(m1[1]),
                t_v0=T0[0] / UM, t_kap0=T0[1] * UM, t_area0=T0[2] / UM ** 2,
                t_v1=T1[0] / UM, t_kap1=T1[1] * UM, t_area1=T1[2] / UM ** 2,
                t_disp=T1[3] / UM, t_mg=T1[4] / UM ** 2, t_cls=T1[5]))
    return rows


def vanish_rows(meas: dict, states, curv_r: float = 2.0) -> list[dict]:
    """Survival rows: faces present in the measured volume at k - 1 and absent at k. D1 gives
    the net swept volume over the interval; with the time-mean area of a face shrinking to
    zero, a0 / 3 (the D1 `geo3` mean with a1 = 0), the displacement is d1. The face moved only
    until it vanished, at t_v from the T2 events (`face_vanish`, or `grain_vanish` of either
    grain); the censored velocity is d1 / (t_v - t_{k-1}) instead of d1 / dt."""
    rows = []
    S = meas["states"]
    for iv in meas["intervals"]:
        k = iv["k"]
        s0, s1 = S[k - 1], S[k]
        d3a = _lut(s0["d3_pair"], s0["d3_kappa"][curv_r], s0["d3_nvalid"][curv_r],
                   s0["d3_cls"])
        present1 = {(int(a), int(b)) for a, b in s1["d3_pair"]}
        area1 = {kk for kk in s1["area"]}
        base = meas["base"]
        st = states[k]
        tv = {}
        gv = {}
        for e in st.events:
            if e["type"] == "face_vanish":
                tv[tuple(sorted(e["pair"]))] = (float(e["time"]), e.get("cause", ""))
            elif e["type"] == "grain_vanish":
                gv[int(e["grain"])] = float(e["time"])
        t0 = states[k - 1].faces
        tr0 = _lut(t0.pair, t0.velocity, t0.curvature, t0.area, t0.M * t0.gamma, t0.cls)
        tstart = states[k - 1].time
        for q, (a, b) in enumerate(iv["d1_pair"]):
            p = (int(a), int(b))
            if p not in d3a or p in present1 or (p[0] * base + p[1]) in area1:
                continue
            k0, n0, c0 = d3a[p]
            if p in tv:
                tvan, cause = tv[p]
            elif p[0] in gv or p[1] in gv:
                tvan = min(gv.get(p[0], np.inf), gv.get(p[1], np.inf))
                cause = "grain_vanish"
            else:
                tvan, cause = np.nan, "unmatched"
            T0 = tr0.get(p, (np.nan,) * 5)
            rows.append(dict(
                k=k, i=p[0], j=p[1], cls=int(c0), dt=iv["dt"], t_life=tvan - tstart,
                cause=cause, d_d1=iv["d1_disp"][q] / UM, area=iv["d1_area"][q] / UM ** 2,
                kap0=k0 * UM, n0=int(n0), t_v0=T0[0] / UM, t_kap0=T0[1] * UM,
                t_area0=T0[2] / UM ** 2, t_mg=T0[3] / UM ** 2, t_cls=T0[4]))
    return rows


def patch_rows(meas: dict, states, min_points: int = 4) -> list[dict]:
    """Patch intervals: (face, cell) present at k - 1 and k with D3 off r 2 h points at both
    states; displacement = net swept volume in the cell / time-mean l1local patch area."""
    rows = []
    S = meas["states"]
    base = meas["base"]
    C3 = 4096 ** 3
    for iv in meas["intervals"]:
        k = iv["k"]
        s0, s1 = S[k - 1], S[k]
        cls1 = _lut(s1["d3_pair"], s1["d3_cls"])
        keys = set(s0["patch_kappa"]) & set(s1["patch_kappa"])
        for key in sorted(keys):
            n0, n1 = s0["patch_kappa_n"][key], s1["patch_kappa_n"][key]
            if n0 < min_points or n1 < min_points:
                continue
            a0, a1 = s0["patch_area"].get(key, 0.0), s1["patch_area"].get(key, 0.0)
            if a0 <= 0 or a1 <= 0:
                continue
            ar = (a0 + a1 + np.sqrt(a0 * a1)) / 3
            code = key // C3
            p = (int(code // base), int(code % base))
            if p not in cls1:
                continue
            net = iv["patch_net"].get(key, 0.0)
            pm0 = s0.get("patch_mesh_kappa", {}).get(key, np.nan)
            pm1 = s1.get("patch_mesh_kappa", {}).get(key, np.nan)
            rows.append(dict(k=k, i=p[0], j=p[1], cell=int(key % C3), cls=int(cls1[p][0]),
                             dt=iv["dt"], d_d1=net / ar / UM, area=ar / UM ** 2,
                             kap0=s0["patch_kappa"][key] * UM,
                             kap1=s1["patch_kappa"][key] * UM, n0=int(n0), n1=int(n1),
                             mk0=pm0 * UM, mk1=pm1 * UM))
    return rows


def to_arrays(rows: list[dict]) -> dict:
    if not rows:
        return {}
    return {k: np.array([r[k] for r in rows]) for k in rows[0]}
