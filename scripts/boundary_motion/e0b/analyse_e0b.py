"""E0b analysis (PLAN E0b, config scripts/boundary_motion/e0b/frozen_config.json).

    uv run --group dev python -W ignore scripts/boundary_motion/e0b/analyse_e0b.py step1
    uv run --group dev python -W ignore scripts/boundary_motion/e0b/analyse_e0b.py step2

step1 (T3a A and A2 only): the class-stratified k^ map and the pooled y_piece map from A (E0's
A measurement, area floor applied), judged on A2 (pooled mixture, per class, y_piece; point
estimate and 95% upper bound), the twin systematic. Writes runs/e0b/step1.json (`maps_pass`)
and results/e0b_step1_*.csv.

step2 (real data, geometry only; refuses unless step 1 passed): E0's step 2 with the
stratified prediction, the area floor, the recalibrated outlier rule and the twin systematic in
the bias bar. No velocity, mobility, class ratio or displacement-on-curvature regression on
real data (G-blind). Writes runs/e0b/step2.json and results/e0b_step2_*.csv.
"""
from __future__ import annotations

import argparse
import json
import pickle
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
OUT = ROOT / "runs" / "e0b"
RES = ROOT / "docs" / "boundary_motion" / "results"
sys.path.insert(0, str(ROOT / "scripts" / "boundary_motion" / "e0"))
import analyse_e0 as X  # noqa: E402

from ggm.motion import e0, e0b  # noqa: E402

UM = X.UM
CFG = json.loads((HERE / "frozen_config.json").read_text())
H = CFG["h_um"]
SB, SL, RB, RL = X.SB, X.SL, X.RB, X.RL
FLOOR = CFG["area_floor"]["min_area_um2"] / H ** 2           # 4 h^2
CLS = CFG["classes"]["names"]
MINR = CFG["classes"]["min_rows"]
C2 = CFG["criteria"]["e2"]
NB = X.NB
DIRS = {ds: ROOT / v["dir"] for ds, v in CFG["datasets"].items()}
CELLS = list(range(len(CLS))) + [-1]                         # -1: no class (pooled values)


def cname(c):
    return CLS[c] if c >= 0 else "none"


# ---------------------------------------------------------------------- inputs
def load_rec(ds, k):
    with open(DIRS[ds] / f"s{k}.pkl", "rb") as fh:
        return pickle.load(fh)


def truth_state(ds, k):
    from ggm.motion.t3 import t3b as T
    st = T.load_t3_state(ROOT / CFG["datasets"][ds]["states"].format(k=k))
    vf = T.valid_fraction(st)
    f = st.faces
    return {tuple(map(int, p)): (c * UM, a / UM ** 2, v, d / UM, int(cl))
            for p, c, a, v, d, cl in zip(f.pair, f.curvature, f.area, vf, f.displacement,
                                         f.cls)}


_RQ = {}


def real_classes(pairs):
    """Classes of real faces from measured orientations (T3a start quats_A, file ids)."""
    if "q" not in _RQ:
        from ggm.motion.properties import PropertyModel
        z = np.load(ROOT / "runs" / "t3a" / "start" / "start.npz")
        q, oid = z["quats_A"], z["orig_id"]
        _RQ["q"] = {int(oid[s]): q[s] for s in range(1, len(oid))}
        _RQ["m"] = PropertyModel.from_dict(json.loads(
            (ROOT / "scripts/boundary_motion/t2/t2_property_model.json").read_text()))
    return e0b.classes_of_pairs(pairs, _RQ["q"], _RQ["m"].classify)


def curv_rows(ds, ks, truth: bool):
    """Faces with a valid k^ in full, even and odd, full rim area >= floor; with `truth` also
    E0's truth rule. Class per row (simulation: state faces; real: orientations)."""
    R = []
    for k in ks:
        rec = load_rec(ds, k)
        C = {v: X.calib(rec["versions"][v]["rim"]) for v in ("full", "even", "odd")}
        cz = {tuple(map(int, p)): c[0] for p, c in zip(rec["versions"]["full"]["rim"]["pair"],
                                                     rec["versions"]["full"]["centroid"])}
        T = truth_state(ds, k) if ds != "real" else {}
        for p, (xf, af, nf) in C["full"].items():
            if p not in C["even"] or p not in C["odd"] or not af >= FLOOR:
                continue
            xe, ae, ne = C["even"][p]
            xo, ao, no = C["odd"][p]
            if not (np.isfinite(xf) and np.isfinite(xe) and np.isfinite(xo)):
                continue
            kt, cl = np.nan, -1
            t = T.get(p)
            if ds != "real":
                cl = t[4] if t is not None else -1
            if truth:
                if t is None or not (np.isfinite(t[0]) and t[2] >= X.CFG["truth"]["min_valid"]
                                     and t[1] >= X.CFG["truth"]["min_area_um2"]):
                    continue
                kt = t[0]
            R.append((k, p[0], p[1], xf, xe, xo, kt, af, nf, ne, no, cz[p], cl))
    a = np.array(R, float).reshape(-1, 13)
    D = {n: a[:, q] for q, n in enumerate(("k", "i", "j", "xf", "xe", "xo", "kt", "A", "nf",
                                            "ne", "no", "z", "cls"))}
    D["pair"] = a[:, 1:3].astype(int)
    D["cls"] = D["cls"].astype(int)
    if ds == "real":
        D["cls"] = real_classes(D["pair"])
    D["zf"] = (D["xf"] - D["kt"]) / np.sqrt(D["nf"])
    D["zd"] = (D["xo"] - D["xe"]) / np.sqrt(D["ne"] + D["no"])
    D["size"] = e0.bins_of(D["A"], SB)
    D["rh"] = e0.bins_of(1.0 / np.maximum(np.abs(D["xf"]), 1e-12) / H, RB)
    return D


def null_rows(ds, ks, which="modelled"):
    R = []
    for k in ks:
        rec = load_rec(ds, k)
        n = rec[f"null_{which}"]
        A = X.size_lookup(rec, n["pair"])
        cz = {tuple(map(int, p)): c[0] for p, c in zip(rec["versions"]["full"]["rim"]["pair"],
                                                     rec["versions"]["full"]["centroid"])}
        for q, p in enumerate(map(lambda x: tuple(map(int, x)), n["pair"])):
            if np.isfinite(n["d"][q]) and np.isfinite(A[q]) and A[q] >= FLOOR:
                R.append((k, p[0], p[1], n["d"][q] / UM, A[q], cz.get(p, np.nan)))
    a = np.array(R, float).reshape(-1, 6)
    D = {n: a[:, q] for q, n in enumerate(("k", "i", "j", "d0", "A", "z"))}
    D["pair"] = a[:, 1:3].astype(int)
    D["size"] = e0.bins_of(D["A"], SB)
    return D


def interval_rows(ds, ks):
    R = []
    for k in ks:
        iv = {}
        for v in ("full", "even", "odd"):
            with open(DIRS[ds] / f"iv_{v}_k{k}.pkl", "rb") as fh:
                o = pickle.load(fh)
            iv[v] = {tuple(map(int, p)): d / UM for p, d in zip(o["pair"], o["d"])}
        T = truth_state(ds, k)
        rec0 = load_rec(ds, k - 1)
        ps = [p for p in iv["full"] if p in iv["even"] and p in iv["odd"] and p in T]
        A = X.size_lookup(rec0, ps)
        for p, a in zip(ps, A):
            vals = (iv["full"][p], iv["even"][p], iv["odd"][p], T[p][3])
            if np.all(np.isfinite(vals)) and np.isfinite(a) and a >= FLOOR:
                R.append((k, p[0], p[1], *vals, a))
    a = np.array(R, float).reshape(-1, 8)
    D = {n: a[:, q] for q, n in enumerate(("k", "i", "j", "df", "de", "do", "dt", "A"))}
    D["pair"] = a[:, 1:3].astype(int)
    D["ef"] = D["df"] - D["dt"]
    D["size"] = e0.bins_of(D["A"], SB)
    return D


def rv(x, w=None):
    return e0.robust_var(x, w)


def wsel(w, s):
    return None if w is None else w[s]


# ---------------------------------------------------------------------- curvature cells
def kcells(D, b, key_f, w=None):
    """{cell: (n, Q_full, Q_null)} and pooled for size bin b (key_f None: no Q_full)."""
    sb = D["size"] == b
    out = {}
    for c in ["pool"] + CELLS:
        s = sb if c == "pool" else sb & (D["cls"] == c)
        qf = rv(D[key_f][s], wsel(w, s)) if key_f else np.nan
        out[c] = (int(s.sum()), qf, rv(D["zd"][s], wsel(w, s)))
    return out


def cell_map(cA):
    """Map side: {cell: (M, stratified)} from A's cells of one bin (fallback pooled)."""
    Mp = cA["pool"][1] / cA["pool"][2]
    return e0b.class_map({c: cA[c][1] for c in CELLS}, {c: cA[c][2] for c in CELLS},
                         {c: cA[c][0] if c >= 0 else 0 for c in CELLS}, Mp, MINR), Mp


def mix(cA, cT, nT, with_obs):
    """Pooled mixture on a target with A's cell map; nT the target's point counts."""
    mp, _ = cell_map(cA)
    M = {c: mp[c][0] for c in CELLS}
    return e0b.mixture({c: nT[c] for c in CELLS}, M, {c: cT[c][2] for c in CELLS},
                       cT["pool"][2], MINR,
                       {c: cT[c][1] for c in CELLS} if with_obs else None,
                       cT["pool"][1] if with_obs else None)


def boot_weights(D, drs):
    return [X.wts(D["pair"], d) for d in drs]


# ---------------------------------------------------------------------- step 1
def step1():
    st, iv = X.CFG["sim_states"], X.CFG["sim_intervals"]
    K = {ds: curv_rows(ds, st, True) for ds in ("A", "A2")}
    N = {ds: null_rows(ds, st) for ds in ("A", "A2")}
    I = {ds: interval_rows(ds, iv) for ds in ("A", "A2")}
    dr = {ds: X.draws(np.r_[K[ds]["pair"].ravel(), N[ds]["pair"].ravel(),
                            I[ds]["pair"].ravel()], seed=sd)
          for ds, sd in (("A", 165), ("A2", 166))}
    WK = {ds: boot_weights(K[ds], dr[ds]) for ds in K}
    # power check of the per-class judge, A only: A against itself with an independent draw set
    WKs = boot_weights(K["A"], X.draws(np.r_[K["A"]["pair"].ravel(), N["A"]["pair"].ravel(),
                                             I["A"]["pair"].ravel()], seed=169))
    WN = {ds: boot_weights(N[ds], dr[ds]) for ds in N}
    WI = {ds: boot_weights(I[ds], dr[ds]) for ds in I}
    lo, hi, ub = C2["pred_lo"], C2["pred_hi"], C2["ub"]
    res = dict(curvature=[], per_class=[], displacement=[], twin=[], cells={})
    totK = len(K["A"]["k"])
    usedK = 0
    ok_mix = ok_cls = ok_y = True
    for b, lab in enumerate(SL):
        cp = {ds: kcells(K[ds], b, "zf") for ds in K}
        cd = {ds: [kcells(K[ds], b, "zf", w) for w in WK[ds]] for ds in K}
        cds = [kcells(K["A"], b, "zf", w) for w in WKs]
        nT = {c: cp["A2"][c][0] for c in CELLS}
        mp, Mp = cell_map(cp["A"])
        res["cells"][lab] = dict(
            A={cname(c) if c != "pool" else c: dict(n=v[0], Q_full=v[1], Q_null=v[2])
               for c, v in cp["A"].items()},
            A2={cname(c) if c != "pool" else c: dict(n=v[0], Q_full=v[1], Q_null=v[2])
                for c, v in cp["A2"].items()},
            map={cname(c): dict(M=mp[c][0], stratified=mp[c][1]) for c in CELLS},
            M_pooled=Mp,
            M_draws={cname(c): [cell_map(d)[0][c][0] for d in cd["A"]] for c in CELLS},
            Q_full_A_draws={cname(c): [d[c][1] if cell_map(d)[0][c][1] else d["pool"][1]
                                       for d in cd["A"]] for c in CELLS})
        nA, nA2 = cp["A"]["pool"][0], cp["A2"]["pool"][0]
        judged = nA >= C2["min_rows"] and nA2 >= C2["min_rows"]
        if nA2 >= 3 and nA >= 3:
            m = mix(cp["A"], cp["A2"], nT, True)
            rd = [mix(a, t, nT, True)["ratio"] for a, t in zip(cd["A"], cd["A2"])]
            pool_r = float(np.sqrt(Mp * cp["A2"]["pool"][2] / cp["A2"]["pool"][1]))
            pool_d = [np.sqrt(a["pool"][1] / a["pool"][2] * t["pool"][2] / t["pool"][1])
                      for a, t in zip(cd["A"], cd["A2"])]
        else:
            m, rd, pool_r, pool_d = dict(ratio=np.nan, shares={}), [], np.nan, []
        c95 = X.ci(rd)
        inside = e0b.judge(m["ratio"], c95[1], lo, hi, ub)
        if judged:
            usedK += nA
            ok_mix &= inside
        res["curvature"].append(dict(
            bin=lab, n_A=nA, n_A2=nA2, judged=judged, ratio=m["ratio"], ratio_ci=c95,
            upper=c95[1], inside=inside, shares_A2={cname(c): v for c, v in m["shares"].items()},
            shares_A={cname(c): cp["A"][c][0] / max(nA, 1) for c in CELLS},
            M_pooled=Mp, ratio_unstratified=pool_r, ratio_unstratified_ci=X.ci(pool_d)))
        for c in range(len(CLS)):
            a_, t_ = cp["A"][c], cp["A2"][c]
            if a_[0] < 3 or t_[0] < 3:
                continue
            ups = X.ci([np.sqrt((a[c][1] / a[c][2]) / (s_[c][1] / s_[c][2]))
                        for a, s_ in zip(cd["A"], cds)])[1]
            powered = ups is not None and ups < ub
            cj = a_[0] >= MINR and t_[0] >= MINR and powered
            r = float(np.sqrt(a_[1] / a_[2] * t_[2] / t_[1]))
            rdc = [np.sqrt(a[c][1] / a[c][2] * t[c][2] / t[c][1])
                   for a, t in zip(cd["A"], cd["A2"])]
            cc = X.ci(rdc)
            ins = e0b.judge(r, cc[1], lo, hi, ub)
            if cj:
                ok_cls &= ins
            res["per_class"].append(dict(bin=lab, cls=CLS[c], n_A=a_[0], n_A2=t_[0], judged=cj,
                                         upper_self_A=ups, powered=powered,
                                         M_A=a_[1] / a_[2], M_A2=t_[1] / t_[2], ratio=r,
                                         ratio_ci=cc, upper=cc[1], inside=ins))
        # twin systematic
        tw = CLS.index("twin")
        ge = CLS.index("general")
        a_, t_ = cp["A"][tw], cp["A2"][tw]
        row = dict(bin=lab, n_A=a_[0], n_A2=t_[0])
        for ds in ("A", "A2"):
            v, g = cp[ds][tw], cp[ds][ge]
            row[f"M_twin_{ds}"] = v[1] / v[2] if v[0] >= 3 else np.nan
            row[f"E_{ds}"] = (v[1] / v[2]) / (g[1] / g[2]) if v[0] >= 3 and g[0] >= 3 else np.nan
        if a_[0] >= MINR and t_[0] >= MINR:
            rdt = [(t[tw][1] / t[tw][2]) / (a[tw][1] / a[tw][2])
                   for a, t in zip(cd["A"], cd["A2"])]
            row["ratio_A2_over_A"] = row["M_twin_A2"] / row["M_twin_A"]
            row["ratio_ci"] = X.ci(rdt)
            row["u"] = e0b.twin_systematic(row["M_twin_A"], row["M_twin_A2"], rdt)
            row["computed"] = True
        else:
            row["computed"] = False
        res["twin"].append(row)
        # displacement (pooled, as E0)
        sN = {ds: N[ds]["size"] == b for ds in N}
        sI = {ds: I[ds]["size"] == b for ds in I}

        def yst(ds, wn=None, wi=None):
            return (rv(N[ds]["d0"][sN[ds]], wsel(wn, sN[ds])),
                    rv(I[ds]["ef"][sI[ds]], wsel(wi, sI[ds])))
        yp = {ds: yst(ds) for ds in N}
        yd = {ds: [yst(ds, wn, wi) for wn, wi in zip(WN[ds], WI[ds])] for ds in N}
        My = yp["A"][1] / yp["A"][0]
        ry = float(np.sqrt(My * yp["A2"][0] / yp["A2"][1]))
        ryd = [np.sqrt(a[1] / a[0] * t[0] / t[1]) for a, t in zip(yd["A"], yd["A2"])]
        cy = X.ci(ryd)
        nn = {ds: (int(sN[ds].sum()), int(sI[ds].sum())) for ds in N}
        yj = min(nn["A"] + nn["A2"]) >= C2["min_rows"]
        yin = e0b.judge(ry, cy[1], lo, hi, ub)
        if yj:
            ok_y &= yin
        res["displacement"].append(dict(
            bin=lab, n_null_A=nn["A"][0], n_iv_A=nn["A"][1], n_null_A2=nn["A2"][0],
            n_iv_A2=nn["A2"][1], judged=yj, M_y_A=My, M_y_A_ci=X.ci([a[1] / a[0]
                                                                     for a in yd["A"]]),
            M_y_A2=yp["A2"][1] / yp["A2"][0], sd_null_A2_um=float(np.sqrt(yp["A2"][0])),
            sd_full_A2_um=float(np.sqrt(yp["A2"][1])), ratio=ry, ratio_ci=cy, upper=cy[1],
            inside=yin, bias_null_A2_um=float(np.mean(N["A2"]["d0"][sN["A2"]]))))
    shareK = usedK / max(totK, 1)
    totY = len(I["A"]["k"])
    usedY = sum(r["n_iv_A"] for r in res["displacement"] if r["judged"])
    shareY = usedY / max(totY, 1)
    us = [r["u"] for r in res["twin"] if r["computed"]]
    umax = max(us) if us else 0.5
    for r in res["twin"]:
        r["u_used"] = r["u"] if r["computed"] else umax
    res["verdict"] = dict(
        curvature_mixture=bool(ok_mix and shareK >= C2["min_row_share"]),
        curvature_per_class=bool(ok_cls),
        displacement=bool(ok_y and shareY >= C2["min_row_share"]),
        judged_row_share_k=shareK, judged_row_share_y=shareY)
    v = res["verdict"]
    res["maps_pass"] = bool(v["curvature_mixture"] and v["curvature_per_class"]
                            and v["displacement"])
    res["rows"] = {ds: dict(curvature=int(len(K[ds]["k"])), null=int(len(N[ds]["k"])),
                            interval=int(len(I[ds]["k"]))) for ds in K}
    res["tails_null"] = {ds: e0b.binned_tail_rates(N[ds]["d0"], N[ds]["size"]) for ds in N}
    (OUT / "step1.json").write_text(json.dumps(res, indent=1, default=float) + "\n")
    X.write_csv(RES / "e0b_step1_curvature.csv", res["curvature"])
    X.write_csv(RES / "e0b_step1_per_class.csv", res["per_class"])
    X.write_csv(RES / "e0b_step1_displacement.csv", res["displacement"])
    X.write_csv(RES / "e0b_step1_twin.csv", res["twin"])
    cells = []
    for lab, cc in res["cells"].items():
        for ds in ("A", "A2"):
            for c, v in cc[ds].items():
                cells.append(dict(bin=lab, dataset=ds, cls=c, **v,
                                  M=v["Q_full"] / v["Q_null"] if v["Q_null"] else np.nan))
    X.write_csv(RES / "e0b_step1_cells.csv", cells)
    print(json.dumps(dict(maps_pass=res["maps_pass"], verdict=v,
                          curvature=[(r["bin"], r["judged"], round(r["ratio"], 3),
                                      r["upper"] and round(r["upper"], 3))
                                     for r in res["curvature"]],
                          per_class=[(r["bin"], r["cls"], r["judged"], round(r["ratio"], 3),
                                      round(r["upper"], 3)) for r in res["per_class"]],
                          displacement=[(r["bin"], r["judged"], round(r["ratio"], 3),
                                         round(r["upper"], 3)) for r in res["displacement"]],
                          twin=res["twin"]), indent=1, default=float))


# ---------------------------------------------------------------------- step 2
def features(rec_full, ds, k):
    """Tier features of one state with the floor and the class of each face."""
    rim = rec_full["rim"]
    C = X.calib(rim)
    vol = dict(zip(np.asarray(rec_full["grain_id"]).tolist(),
                   np.asarray(rec_full["grain_vol"]).tolist()))
    ext = set(rec_full["ext"]) if "ext" in rec_full else None
    P = [p for p, c in C.items() if np.isfinite(c[0]) and c[1] >= FLOOR]
    x = np.array([C[p][0] for p in P])
    A = np.array([C[p][1] for p in P])
    vi = np.array([vol.get(p[0], np.nan) for p in P])
    vj = np.array([vol.get(p[1], np.nan) for p in P])
    if ds == "real":
        cl = real_classes(np.array(P).reshape(-1, 2))
    elif ds in ("A", "A2"):
        T = truth_state(ds, k)
        cl = np.array([T[p][4] if p in T else -1 for p in P], int)
    else:
        cl = np.full(len(P), -1, int)
    wall = (np.array([(p[0] in ext) or (p[1] in ext) for p in P]) if ext is not None
            else np.zeros(len(P), bool))
    return dict(x=x, A=A, lev=A * x ** 2, smaller=np.sign(x) != np.sign(vi - vj), wall=wall,
                nv=np.array([C[p][2] for p in P]), cls=cl)


def step2():
    s1 = json.loads((OUT / "step1.json").read_text())
    if not s1.get("maps_pass"):
        sys.exit("step 1 maps did not pass: stop rule")
    st = X.CFG["sim_states"]
    KA, KR = curv_rows("A", st, False), curv_rows("real", [0], False)
    NA, NA2, NR = null_rows("A", st), null_rows("A2", st), null_rows("real", [0])
    NAi, NRi = null_rows("A", st, "offset_ignored"), null_rows("real", [0], "offset_ignored")
    drA = X.draws(np.r_[KA["pair"].ravel(), NA["pair"].ravel()], seed=167)
    drR = X.draws(np.r_[KR["pair"].ravel(), NR["pair"].ravel()], seed=168)
    WKA, WKR = boot_weights(KA, drA), boot_weights(KR, drR)
    WNA, WNR = boot_weights(NA, drA), boot_weights(NR, drR)
    cells = s1["cells"]
    mapped = [b for b in SL if cells[b]["A"]["pool"]["n"] >= C2["min_rows"]]

    def nearest(b):
        i = SL.index(b)
        return b if b in mapped else min(mapped, key=lambda m: abs(SL.index(m) - i))

    def Mcell(b, c, q=None):
        nb = nearest(b)
        return (cells[nb]["map"][cname(c)]["M"] if q is None
                else cells[nb]["M_draws"][cname(c)][q])

    res = dict(curvature=[], curvature_class=[], curvature_Rh=[], displacement=[],
               offset_ignored=[])
    qcell_R = {}                      # (bin, cell) -> real Q_null with target fallback
    qcell_R_draws = {}
    for b, lab in enumerate(SL):
        cR = kcells(KR, b, None)
        cA = kcells(KA, b, None)
        cRd = [kcells(KR, b, None, w) for w in WKR]
        cAd = [kcells(KA, b, None, w) for w in WKA]
        nR = {c: cR[c][0] for c in CELLS}
        F2 = cR["pool"][2] / cA["pool"][2]
        F2d = [r["pool"][2] / a["pool"][2] for r, a in zip(cRd, cAd)]
        M = {c: Mcell(lab, c) for c in CELLS}
        mx = e0b.mixture(nR, M, {c: cR[c][2] for c in CELLS}, cR["pool"][2], MINR)
        mxd = [e0b.mixture(nR, {c: Mcell(lab, c, q) for c in CELLS},
                           {c: r[c][2] for c in CELLS}, r["pool"][2], MINR)["pred"]
               for q, r in enumerate(cRd)]
        for c in CELLS:
            small = nR[c] < MINR or not np.isfinite(cR[c][2])
            qcell_R[(lab, c)] = cR["pool"][2] if small else cR[c][2]
            qcell_R_draws[(lab, c)] = [r["pool"][2] if small else r[c][2] for r in cRd]
        sR = KR["size"] == b
        lev = KR["A"][sR] * KR["xf"][sR] ** 2
        ag = np.sign(KR["xe"][sR]) == np.sign(KR["xo"][sR])
        res["curvature"].append(dict(
            bin=lab, map_bin=nearest(lab), n_real=cR["pool"][0], n_A=cA["pool"][0],
            Q_null_real=cR["pool"][2], Q_null_A=cA["pool"][2], F2=F2, F2_ci=X.ci(F2d),
            Q_full_real_pred=mx["pred"], Q_full_real_pred_ci=X.ci(mxd),
            Q_full_A=cells[nearest(lab)]["A"]["pool"]["Q_full"],
            shares_real={cname(c): v for c, v in mx["shares"].items()},
            krms_real_per_um=float(np.sqrt(rv(KR["xf"][sR]))) if sR.sum() >= 3 else np.nan,
            sign_agree_real=float(np.mean(ag)) if sR.any() else np.nan,
            sign_agree_lev_real=float(lev[ag].sum() / lev.sum()) if sR.any() else np.nan,
            var_null_plain_real=float(np.var(KR["zd"][sR])) if sR.any() else np.nan,
            **{f"{k}_real": v for k, v in e0.tail_rates(KR["zd"][sR]).items()}))
        for c in CELLS:
            res["curvature_class"].append(dict(bin=lab, cls=cname(c), n_real=nR[c],
                                               n_A=cA[c][0], Q_null_real=cR[c][2],
                                               Q_null_A=cA[c][2], M_map=M[c],
                                               stratified=cells[nearest(lab)]["map"][cname(c)][
                                                   "stratified"]))
    for b, lab in enumerate(RL):
        sR, sA = KR["rh"] == b, KA["rh"] == b
        f = rv(KR["zd"][sR]) / rv(KA["zd"][sA])
        fd = [rv(KR["zd"][sR], wr[sR]) / rv(KA["zd"][sA], wa[sA]) for wr, wa in zip(WKR, WKA)]
        res["curvature_Rh"].append(dict(bin=f"Rh {lab}", n_real=int(sR.sum()),
                                        n_A=int(sA.sum()), Q_null_real=rv(KR["zd"][sR]),
                                        Q_null_A=rv(KA["zd"][sA]), F2=f, F2_ci=X.ci(fd)))
    y1 = {r["bin"]: r for r in s1["displacement"]}
    for grp, (NAx, NRx) in (("displacement", (NA, NR)), ("offset_ignored", (NAi, NRi))):
        for b, lab in enumerate(SL):
            sA, sR = NAx["size"] == b, NRx["size"] == b
            vA, vR = rv(NAx["d0"][sA]), rv(NRx["d0"][sR])
            row = dict(bin=lab, n_real=int(sR.sum()), n_A=int(sA.sum()), var_d0_real=vR,
                       var_d0_A=vA, F2_y=vR / vA,
                       bias_mean_real=float(np.average(NRx["d0"][sR], weights=NRx["A"][sR]))
                       if sR.any() else np.nan,
                       bias_median_real=float(np.median(NRx["d0"][sR])) if sR.any() else np.nan,
                       var_d0_plain_real=float(np.var(NRx["d0"][sR])) if sR.any() else np.nan,
                       **{f"{k}_real": v for k, v in e0.tail_rates(NRx["d0"][sR]).items()})
            if grp == "displacement":
                row["F2_y_ci"] = X.ci([rv(NR["d0"][sR], wr[sR]) / rv(NA["d0"][sA], wa[sA])
                                       for wr, wa in zip(WNR, WNA)])
                My = y1[lab]["M_y_A"]
                row.update(M_y_A=My, M_y_A_ci=y1[lab]["M_y_A_ci"],
                           sd_full_y_real_pred_um=float(np.sqrt(My * vR)),
                           sd_null_real_um=float(np.sqrt(vR)))
            res[grp].append(row)
    # layers 22-45 (0-based 21-44) against the rest, by face centroid z
    zlo, zhi = (21 - 0.5) * H * UM, (44 + 0.5) * H * UM
    lay = []
    for nm, D, key in (("curvature", KR, "zd"), ("displacement", NR, "d0")):
        bad = (D["z"] >= zlo) & (D["z"] <= zhi)
        DA = KA if nm == "curvature" else NA
        badA = (DA["z"] >= zlo) & (DA["z"] <= zhi)
        for g, s, sa in (("layers 22-45", bad, badA), ("other layers", ~bad, ~badA)):
            lay.append(dict(quantity=nm, group=g, n_real=int(s.sum()), n_A=int(sa.sum()),
                            var_real=rv(D[key][s]), var_A=rv(DA[key][sa]),
                            ratio=rv(D[key][s]) / rv(DA[key][sa])))
    res["layers"] = lay
    # outlier rule (recalibrated)
    tails = {nm: e0b.binned_tail_rates(D["d0"], D["size"]) for nm, D in
             (("A", NA), ("A2", NA2), ("real", NR))}
    rule = e0b.outlier_rule(tails["real"]["gt4"], tails["A"]["gt4"], tails["A2"]["gt4"],
                            CFG["criteria"]["e4"]["factor"])
    rule.update(tails=tails, proposal="keep frozen broad background only"
                if rule["keep_background_only"] else
                "add pre-fit flag: |d0 - median_b| > 4 robust sd of its size bin at either end "
                "state; report with and without")
    res["outlier_rule"] = rule
    # tier features
    recR = load_rec("real", 0)
    FR = [features(recR["versions"]["full"], "real", 0)]
    FS = [features(load_rec(ds, k)["versions"]["full"], ds, k) for ds in ("A", "A2")
          for k in st[1:]]
    tiers = dict(real=X.features_summary(FR), T3b_A_A2=X.features_summary(FS))
    for nm, d in (("T2", ROOT / "runs/m1c"), ("H1", ROOT / "runs/h1/m1c")):
        used = json.loads((d / "placements_used.json").read_text())["used"][:3]
        F = []
        for p in used:
            with open(d / f"t2_p{p}.pkl", "rb") as fh:
                m = pickle.load(fh)
            for s in m["states"]:
                F.append(features(dict(rim=s["rim"]["raw"], grain_id=s["grain_id"],
                                       grain_vol=s["grain_vol"]), nm, None))
        tiers[nm] = X.features_summary(F)
        tiers[nm]["placements"] = used
    dist = {nm: float(sum(abs(tiers["real"][k] - tiers[nm][k]) for k in X.TIER_KEYS))
            for nm in ("T3b_A_A2", "T2", "H1")}
    dist["T2/H1"] = 0.5 * (dist["T2"] + dist["H1"])
    cshare = {}
    for nm, F in (("real", FR), ("A_s1-5", FS[:5]), ("A2_s1-5", FS[5:])):
        cl = np.concatenate([f["cls"] for f in F])
        lv = np.concatenate([f["lev"] for f in F])
        Ar = np.concatenate([f["A"] for f in F])
        cshare[nm] = {cname(c): dict(face=float(np.mean(cl == c)),
                                     area=float(Ar[cl == c].sum() / Ar.sum()),
                                     leverage=float(lv[cl == c].sum() / lv.sum()))
                      for c in CELLS}
    res["tiers"] = dict(features=tiers, L1=dist, class_shares=cshare,
                        nearer="T3b" if dist["T3b_A_A2"] <= dist["T2/H1"] else "T2/H1")
    # dilution forecast with per-row cell noise
    bins_d = X.M1C["fit"]["size_bins_h2"]
    xA = np.concatenate([f["x"] for f in FS[:5]])
    AA = np.concatenate([f["A"] for f in FS[:5]])
    nvA = np.concatenate([f["nv"] for f in FS[:5]])
    clA = np.concatenate([f["cls"] for f in FS[:5]])
    xR, AR, nvR, clR = FR[0]["x"], FR[0]["A"], FR[0]["nv"], FR[0]["cls"]
    bA, bR = e0.bins_of(AA, SB), e0.bins_of(AR, SB)
    tw = CLS.index("twin")
    u_by_bin = {r["bin"]: r["u_used"] for r in s1["twin"]}

    def qA_rows(q=None):
        out = np.empty(len(xA))
        for i, (b, c) in enumerate(zip(bA, clA)):
            nb = nearest(SL[b])
            out[i] = (cells[nb]["Q_full_A_draws"][cname(c)][q] if q is not None else
                      (cells[nb]["A"][cname(c)]["Q_full"] if cells[nb]["map"][cname(c)][
                          "stratified"] else cells[nb]["A"]["pool"]["Q_full"]))
        return out

    def qR_rows(q=None, twin_scale=1.0):
        out = np.empty(len(xR))
        for i, (b, c) in enumerate(zip(bR, clR)):
            lab = SL[b]
            qn = qcell_R[(lab, c)] if q is None else qcell_R_draws[(lab, c)][q]
            s = 1.0
            if c == tw and twin_scale != 1.0:
                s = (1 + u_by_bin[lab]) if twin_scale > 1 else 1 / (1 + u_by_bin[lab])
            out[i] = Mcell(lab, c, q) * qn * s
        return out

    qA, qR = qA_rows(), qR_rows()
    D_sim = e0.dilution_factor(xA, AA, nvA, qA * nvA, AA, bins_d)
    D_real = e0.dilution_factor(xR, AR, nvR, qR * nvR, AR, bins_d)
    delta = D_real / D_sim - 1
    D_up = e0.dilution_factor(xR, AR, nvR, qR_rows(None, 2.0) * nvR, AR, bins_d)
    D_dn = e0.dilution_factor(xR, AR, nvR, qR_rows(None, 0.5) * nvR, AR, bins_d)
    d_cm = max(abs(D_up / D_real - 1), abs(D_dn / D_real - 1))
    deltas = []
    for q in range(NB):
        deltas.append(e0.dilution_factor(xR, AR, nvR, qR_rows(q) * nvR, AR, bins_d)
                      / e0.dilution_factor(xA, AA, nvA, qA_rows(q) * nvA, AA, bins_d) - 1)
    bar = [-7.4 + 100 * min(delta - d_cm, 0), -3.2 + 100 * max(delta + d_cm, 0)]
    lev = AR * xR ** 2
    Lb = np.array([lev[bR == q].sum() for q in range(len(SL))]) / lev.sum()
    F2b = np.array([r["F2"] for r in res["curvature"]])
    okb = np.isfinite(F2b)
    Fw = float(np.sqrt(np.sum(Lb[okb] * F2b[okb]) / np.sum(Lb[okb])))
    res["bias_bar"] = dict(
        D_sim=D_sim, D_real=D_real, delta=delta, delta_ci=X.ci(deltas),
        D_real_twin_up=D_up, D_real_twin_down=D_dn, delta_cm=d_cm, widened_bar_pct=bar,
        W=(5.2 + 100 * (abs(delta) + d_cm)) / 5.2, F_widening=Fw,
        leverage_share_by_size=dict(zip(SL, Lb.tolist())),
        noise_share=dict(A_model=float(np.nanmean(1 - X._lam(xA, AA, nvA, nvA, bins_d))),
                         A_measured=float(np.nanmean(1 - X._lam(xA, AA, nvA, qA * nvA,
                                                                bins_d))),
                         real_model=float(np.nanmean(1 - X._lam(xR, AR, nvR, nvR, bins_d))),
                         real_measured=float(np.nanmean(1 - X._lam(xR, AR, nvR, qR * nvR,
                                                                   bins_d)))))
    res["label_noise"] = dict(real=X.label_noise_real(),
                              calibration_A_s0=X.label_noise_calibration())
    cal = res["label_noise"]["calibration_A_s0"]
    lr = res["label_noise"]["real"]["lonely_rate"]
    pp, ll = [c["p"] for c in cal], [c["lonely_rate"] for c in cal]
    res["label_noise"]["p_est"] = (float(np.interp(lr, ll, pp)) if ll[0] <= lr <= ll[-1] else
                                   f"outside the grid: real lonely rate {lr:.4f}, grid "
                                   f"{ll[0]:.4f}-{ll[-1]:.4f}")
    res["rows"] = dict(curv_A=int(len(KA["k"])), curv_real=int(len(KR["k"])),
                       null_A=int(len(NA["k"])), null_A2=int(len(NA2["k"])),
                       null_real=int(len(NR["k"])), real_cls_missing=int((KR["cls"] < 0).sum()))
    res["prep_real"] = recR["prep"]
    res["mesh_real"] = {v: recR["versions"][v]["mesh_stats"] for v in ("full", "even", "odd")}
    (OUT / "step2.json").write_text(json.dumps(res, indent=1, default=float) + "\n")
    X.write_csv(RES / "e0b_step2_curvature.csv", res["curvature"] + res["curvature_Rh"])
    X.write_csv(RES / "e0b_step2_curvature_class.csv", res["curvature_class"])
    X.write_csv(RES / "e0b_step2_displacement.csv",
                [dict(group="modelled", **r) for r in res["displacement"]]
                + [dict(group="offset ignored", **r) for r in res["offset_ignored"]])
    X.write_csv(RES / "e0b_step2_layers.csv", lay)
    X.write_csv(RES / "e0b_step2_tiers.csv", [dict(dataset=k, L1=dist.get(k), **v)
                                              for k, v in tiers.items()])
    summ = {k: res[k] for k in ("bias_bar", "outlier_rule", "label_noise", "rows", "prep_real")}
    summ["tiers"] = dict(L1=dist, nearer=res["tiers"]["nearer"], class_shares=cshare)
    (RES / "e0b_summary.json").write_text(json.dumps(dict(
        step1=dict(maps_pass=s1["maps_pass"], verdict=s1["verdict"]), step2=summ),
        indent=1, default=float) + "\n")
    print(json.dumps(summ, indent=1, default=float))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=("step1", "step2"))
    a = ap.parse_args()
    step1() if a.step == "step1" else step2()


if __name__ == "__main__":
    main()
