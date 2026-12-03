"""M1b tables: `indicators.measure_sequence` output of one placement joined to the
groundtruth. Units in the tables: um, min, 1/um (velocities um/min, M gamma um^2/min).

- `face_rows`: survivors, faces present in the measured volumes at k - 1 and k, with every
  indicator at both states, every displacement arm and the truth.
- `vanish_rows`: faces present at k - 1 and gone at k, with the indicators at k - 1, D1, the
  T2 event (face or grain vanishing) and the truth at k - 1.
- `grain_rows`: grains present at k - 1 that vanish before k (T2 grain_vanish event), with
  voxel volume and the mesh grain integrals at k - 1.
"""
from __future__ import annotations

import numpy as np

from ..properties import PropertyModel
from .indicators import RIM_ARMS

UM = 1e-3


def _lut(pairs, *vals):
    return {(int(a), int(b)): tuple(v[q] for v in vals) for q, (a, b) in enumerate(pairs)}


def classifier(states):
    """Class of a pair (i, j) at state k from the grain orientations (the T2 criteria)."""
    pm = PropertyModel.from_dict(states[0].property_model) if states[0].property_model \
        else None
    luts = [{int(g): q for g, q in zip(st.grains.grain_id, st.grains.quat)} for st in states]

    def cls(k, pairs):
        pairs = np.asarray(pairs).reshape(-1, 2)
        if pm is None or not len(pairs):
            return np.full(len(pairs), -1)
        q1 = np.array([luts[k][int(a)] for a in pairs[:, 0]])
        q2 = np.array([luts[k][int(b)] for b in pairs[:, 1]])
        return np.asarray(pm.classify(q1, q2), int)
    return cls


def _state_lut(s):
    """{pair: dict of indicator values (1/um) and diagnostics} for one measured state."""
    out = {}
    for q, p in enumerate(map(tuple, s["d3_pair"].tolist())):
        out[p] = dict(d3_15=s["d3_kappa"][1.5][q] * UM, d3_20=s["d3_kappa"][2.0][q] * UM,
                      n15=int(s["d3_nvalid"][1.5][q]), n20=int(s["d3_nvalid"][2.0][q]),
                      npts=int(s["d3_npts"][q]))
    for arm in RIM_ARMS:
        rc = s.get("rim", {}).get(arm)
        if rc is None:
            continue
        for q, p in enumerate(map(tuple, rc["pair"].tolist())):
            d = out.setdefault(p, {})
            d[f"rim_{arm}"] = rc["kappa"][q] * UM
            d[f"rimA_{arm}"] = rc["area"][q] / UM ** 2
            d[f"rimq_{arm}"] = rc["q"][q]
    if "mesh_pair" in s:
        for q, p in enumerate(map(tuple, s["mesh_pair"].tolist())):
            d = out.setdefault(p, {})
            d["taubin"] = s["mesh_kappa"][q] * UM
            d["tnin"] = int(s["mesh_nin"][q])
    return out


IND_KEYS = ("d3_15", "d3_20", "n15", "n20", "npts", "taubin", "tnin") + tuple(
    f"{a}_{arm}" for arm in RIM_ARMS for a in ("rim", "rimA", "rimq"))


def _ind(d, suffix):
    return {f"{k}{suffix}": d.get(k, np.nan) for k in IND_KEYS}


def face_rows(meas: dict, states, cls_fn=None) -> list[dict]:
    rows = []
    S = meas["states"]
    luts = [_state_lut(s) for s in S]
    present = [{tuple(p) for p in s["d3_pair"].tolist()} for s in S]
    for iv in meas["intervals"]:
        k = iv["k"]
        mesh = {}
        if "mesh_pair" in iv:
            for q, p in enumerate(map(tuple, iv["mesh_pair"].tolist())):
                mesh[p] = dict({f"d_mesh_{r}": v[q] / UM for r, v in iv["mesh_disp"].items()},
                               rej=iv["mesh_rej"][q], npa=int(iv["mesh_npa"][q]),
                               npb=int(iv["mesh_npb"][q]), drop3h=iv["mesh_drop3h"][q])
        t0, t1 = states[k - 1].faces, states[k].faces
        tr0 = _lut(t0.pair, t0.velocity, t0.curvature, t0.area)
        tr1 = _lut(t1.pair, t1.velocity, t1.curvature, t1.area, t1.displacement,
                   t1.M * t1.gamma, t1.cls)
        dt = float(states[k].time - states[k - 1].time)
        pairs = [tuple(map(int, p)) for p in iv["d1_pair"]]
        surv = [q for q, p in enumerate(pairs) if p in present[k - 1] and p in present[k]]
        cl = cls_fn(k, [pairs[q] for q in surv]) if cls_fn else np.full(len(surv), -1)
        for c, q in zip(cl, surv):
            p = pairs[q]
            T0 = tr0.get(p, (np.nan,) * 3)
            T1 = tr1.get(p, (np.nan,) * 7)
            r = dict(k=k, i=p[0], j=p[1], cls=int(c), dt=dt,
                     d_d1=iv["d1_disp"][q] / UM, area_d1=iv["d1_area"][q] / UM ** 2,
                     t_v0=T0[0] / UM, t_kap0=T0[1] * UM, t_area0=T0[2] / UM ** 2,
                     t_v1=T1[0] / UM, t_kap1=T1[1] * UM, t_area1=T1[2] / UM ** 2,
                     t_disp=T1[3] / UM, t_mg=T1[4] / UM ** 2, t_cls=T1[5])
            r.update(mesh.get(p, {f"d_mesh_{rr}": np.nan for rr in ("piece", "cap3h", "none")}))
            r.update(_ind(luts[k - 1].get(p, {}), "_0"))
            r.update(_ind(luts[k].get(p, {}), "_1"))
            rows.append(r)
    return rows


def _events(st):
    fv, gv = {}, {}
    for e in st.events:
        if e["type"] == "face_vanish":
            fv[tuple(sorted(int(x) for x in e["pair"]))] = float(e["time"])
        elif e["type"] == "grain_vanish":
            gv[int(e["grain"])] = float(e["time"])
    return fv, gv


def vanish_rows(meas: dict, states, cls_fn=None) -> list[dict]:
    rows = []
    S = meas["states"]
    luts = [_state_lut(s) for s in S]
    present = [{tuple(p) for p in s["d3_pair"].tolist()} for s in S]
    for iv in meas["intervals"]:
        k = iv["k"]
        fv, gv = _events(states[k])
        t0 = states[k - 1].faces
        tr0 = _lut(t0.pair, t0.velocity, t0.curvature, t0.area, t0.M * t0.gamma, t0.cls)
        tstart = float(states[k - 1].time)
        pairs = [tuple(map(int, p)) for p in iv["d1_pair"]]
        van = [q for q, p in enumerate(pairs) if p in present[k - 1] and p not in present[k]]
        cl = cls_fn(k - 1, [pairs[q] for q in van]) if cls_fn else np.full(len(van), -1)
        for c, q in zip(cl, van):
            p = pairs[q]
            g_v = [g for g in p if g in gv]
            if g_v:
                g = min(g_v, key=lambda x: gv[x])
                tv, cause = gv[g], "grain_vanish"
            elif p in fv:
                g, tv, cause = -1, fv[p], "face_vanish"
            else:
                g, tv, cause = -1, np.nan, "unmatched"
            T0 = tr0.get(p, (np.nan,) * 5)
            r = dict(k=k, i=p[0], j=p[1], cls=int(c), dt=float(states[k].time - tstart),
                     t_life=tv - tstart, cause=cause, grain=g,
                     d_d1=iv["d1_disp"][q] / UM, area_d1=iv["d1_area"][q] / UM ** 2,
                     t_v0=T0[0] / UM, t_kap0=T0[1] * UM, t_area0=T0[2] / UM ** 2,
                     t_mg=T0[3] / UM ** 2, t_cls=T0[4])
            r.update(_ind(luts[k - 1].get(p, {}), "_0"))
            rows.append(r)
    return rows


def grain_rows(meas: dict, states) -> list[dict]:
    rows = []
    S = meas["states"]
    for iv in meas["intervals"]:
        k = iv["k"]
        _, gv = _events(states[k])
        s0 = S[k - 1]
        vol = dict(zip(s0["grain_id"].tolist(), s0["grain_vol"].tolist()))
        gi = s0.get("grains", {})
        tstart = float(states[k - 1].time)
        tg = states[k - 1].grains
        tvol = dict(zip(tg.grain_id.tolist(), tg.volume.tolist()))
        trate = dict(zip(tg.grain_id.tolist(), tg.volume_rate.tolist()))
        for g, tv in gv.items():
            if g not in vol or g not in gi:
                continue
            G = gi[g]
            rows.append(dict(k=k, grain=g, t_life=tv - tstart,
                             dt=float(states[k].time - tstart), vol=vol[g] / UM ** 3,
                             curv=G["curv"] / UM, tl_turn=G["tl_turn"] / UM, E=G["E"] / UM,
                             area=G["area"] / UM ** 2, wall=G["wall"],
                             open_edges=G["open_edges"],
                             t_vol=tvol.get(g, np.nan) / UM ** 3,
                             t_rate=trate.get(g, np.nan) / UM ** 3))
    return rows


def to_arrays(rows: list[dict]) -> dict:
    if not rows:
        return {}
    keys = list(dict.fromkeys(k for r in rows for k in r))
    return {k: np.array([r.get(k, np.nan) for r in rows]) for k in keys}
