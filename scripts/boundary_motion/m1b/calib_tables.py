"""M1b exact-bed tables from runs/m1b/calib.pkl (helpers shared by the calibration analysis).

Face-state rows: one per face and state with every indicator (1/um), truth curvature, truth
area, R/h (2 / |kappa| / h) and the mesh diagnostics; interval rows for T1v and T1g with every
displacement arm against the truth; grain rows with the MacPherson-Srolovitz integral against
the truth curvature integral.
"""
from __future__ import annotations

import numpy as np

from ggm.motion.m1 import geom
from ggm.motion.m1.indicators import RIM_ARMS

UM = 1e-3
H_UM = 4.0


def _lut(pairs, *vals):
    return {(int(a), int(b)): tuple(v[q] for v in vals) for q, (a, b) in enumerate(pairs)}


def _indicators(rec, p):
    out = {}
    d3 = _lut(rec["d3_pair"], rec["d3_kappa"][1.5], rec["d3_kappa"][2.0],
              rec["d3_nvalid"][1.5], rec["d3_nvalid"][2.0])
    v = d3.get(p, (np.nan, np.nan, 0, 0))
    out.update(d3_15=v[0] * UM, d3_20=v[1] * UM, n15=v[2], n20=v[3])
    for arm in RIM_ARMS:
        rc = rec["rim"][arm]
        v = _lut(rc["pair"], rc["kappa"], rc["area"], rc["q"]).get(p, (np.nan,) * 3)
        out[f"rim_{arm}"] = v[0] * UM
        out[f"rimA_{arm}"] = v[1] / UM ** 2
        out[f"rimq_{arm}"] = v[2]
    v = _lut(rec["mesh_pair"], rec["mesh_kappa"], rec["mesh_nin"]).get(p, (np.nan, 0))
    out.update(taubin=v[0] * UM, tnin=v[1])
    return out


def _grain_truth(pairs, kappa, area):
    """int kappa_g dA per grain, kappa_g positive for a convex grain (= -kappa_N23 for the
    face's i, +kappa_N23 for its j)."""
    tot = {}
    for (a, b), k, A in zip(pairs, kappa, area):
        if not (np.isfinite(k) and np.isfinite(A)):
            continue
        tot[int(a)] = tot.get(int(a), 0.0) - k * A
        tot[int(b)] = tot.get(int(b), 0.0) + k * A
    return tot


def face_table(cal) -> list[dict]:
    rows = []
    for e in cal["exact"]:
        rec = e["rec"]
        for p, (k, A) in e["truth"].items():
            if not np.isfinite(A):
                A = np.nan
            r = dict(bed=e["kind"], cfg=f"{e['kind']}-{e['a']}-{e['b']}", place=e["place"],
                     state=0, i=p[0], j=p[1], t_kap=k * UM, t_area=A / UM ** 2 if
                     np.isfinite(A) else np.nan)
            r.update(_indicators(rec, p))
            rows.append(r)
    for s in cal["seq"]:
        for k, (rec, tr) in enumerate(zip(s["meas"]["states"], s["truth"])):
            for q, p in enumerate(map(tuple, tr["pair"].tolist())):
                r = dict(bed=s["bed"], cfg=s["bed"], place=s["seed"], state=k, i=p[0], j=p[1],
                         t_kap=tr["kappa"][q] * UM, t_area=tr["area"][q] / UM ** 2)
                r.update(_indicators(rec, p))
                rows.append(r)
    for r in rows:
        r["R_h"] = 2 / abs(r["t_kap"]) / H_UM if r["t_kap"] != 0 else np.inf
        r["A_h2"] = (r["t_area"] if np.isfinite(r["t_area"]) else r["rimA_raw"]) / H_UM ** 2
    return rows


def interval_table(cal) -> list[dict]:
    rows = []
    for s in cal["seq"]:
        m = s["meas"]
        for iv in m["intervals"]:
            k = iv["k"]
            tr = s["truth"][k]
            T = _lut(tr["pair"], tr["disp"], tr["area"])
            d1 = _lut(iv["d1_pair"], iv["d1_disp"])
            ms = _lut(iv["mesh_pair"], iv["mesh_disp"]["piece"], iv["mesh_disp"]["cap3h"],
                      iv["mesh_disp"]["none"], iv["mesh_rej"], iv["mesh_npa"], iv["mesh_npb"],
                      iv["mesh_drop3h"])
            for p, (dt, A) in T.items():
                v = ms.get(p, (np.nan,) * 4 + (0, 0, np.nan))
                rows.append(dict(bed=s["bed"], place=s["seed"], k=k, i=p[0], j=p[1],
                                 t_disp=dt / UM, t_area=A / UM ** 2,
                                 d1=d1.get(p, (np.nan,))[0] / UM, piece=v[0] / UM,
                                 cap3h=v[1] / UM, none=v[2] / UM, rej=v[3], npa=v[4],
                                 npb=v[5], drop3h=v[6]))
    return rows


def grain_table(cal) -> list[dict]:
    rows = []
    for e in cal["exact"]:
        if e["kind"] != "bubble":
            continue
        tp = list(e["truth"])
        tg = _grain_truth(tp, [e["truth"][p][0] for p in tp], [e["truth"][p][1] for p in tp])
        for g, G in e["rec"]["grains"].items():
            if g == 3 or g not in tg:
                continue
            rows.append(dict(bed="bubble", cfg=f"bubble-{e['a']}-{e['b']}", place=e["place"],
                             grain=g, t_int=tg[g] / UM, ms=geom.ms_integral(G) / UM,
                             curv=G["curv"] / UM, tl=G["tl_turn"] / UM, E=G["E"] / UM,
                             area=G["area"] / UM ** 2, wall=G["wall"]))
    for s in cal["seq"]:
        if s["bed"] != "t1v":
            continue
        for k, (rec, tr) in enumerate(zip(s["meas"]["states"], s["truth"])):
            tg = _grain_truth(tr["pair"], tr["kappa"], tr["area"])
            for g, G in rec["grains"].items():
                if g not in tg:
                    continue
                rows.append(dict(bed="t1v", cfg="t1v", place=s["seed"], grain=g, state=k,
                                 t_int=tg[g] / UM, ms=geom.ms_integral(G) / UM,
                                 curv=G["curv"] / UM, tl=G["tl_turn"] / UM, E=G["E"] / UM,
                                 area=G["area"] / UM ** 2, wall=G["wall"]))
    return rows


def arrays(rows):
    keys = list(dict.fromkeys(k for r in rows for k in r))
    return {k: np.array([r.get(k, np.nan) for r in rows]) for k in keys}
