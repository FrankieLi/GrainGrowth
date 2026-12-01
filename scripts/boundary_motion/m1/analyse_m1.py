"""M1 step 2: class mobility recovery on T2 anisotropic (PLAN M1, judging clauses a-d).

Design (D-20261130-N111; fixed after an exploratory look at placement 3 (coverage, D3
noise against truth, plain regressions) and before the bootstrap run; one smoke run with 6
draws preceded it; only the post-hoc survival variant was added after the smoke run):
- Rows: face intervals present in both measured states (survivors), placements 3, 4, 5 pooled
  with weight 1/3 each; classes from the grain misorientations (the T2 criteria).
- In regime: D3 off r 2 h (balls of 2 h and 4 h free of a third grain) has a value at state
  k - 1 or k. x1 = mean of the available D3 values; x2 = mean of the mesh taubin interior
  companion; y = displacement / dt with displacement from mesh lap ray (cap 3 h, N103; the S1
  default) or D1 l1local (the paired check), on the rows where both exist.
- Headline: mixture with a background component, errors-in-variables by the two curvature
  indicators (`eiv=factor`); variants: tau1 fixed at the S1 network-face error 1.5e-3 per um,
  no EIV, no background.
- References: (b) the T2 groundtruth fit, truth v against truth kappa per class over states
  0-4 (faces with curvature valid fraction >= 0.2 and area >= 4 um^2, as T2's read-back),
  and the same truth on the estimator rows with the estimator pairing (interval displacement
  over dt against the mean of the two states' curvature); assigned values: the property
  model means and the curvature-weighted mean of the faces' assigned M gamma.
- Bootstrap over grains (rows weighted by (n_i + n_j) / 2), the same draws for every arm.
- (c) 5% of the face intervals (drawn once, seed 2026) get a uniform random velocity in
  +-3 times the 99th percentile of |y|.
- (d) survival rows: faces present at k - 1 and gone at k; velocity d1 / t_life (T2 event
  time), curvature 2 kappa(k - 1) (a face of a shrinking grain moves on average twice its
  starting speed when kappa grows as 1 / R and R^2 falls linearly; self-similar sphere).
- Faces against patches: cells of 4 h (16 um); patch rows with D3 points at both states,
  D1 swept volume per cell; faces restricted to the faces that give patch rows.

    uv run --group dev python -W ignore scripts/boundary_motion/m1/analyse_m1.py
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import pickle
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from ggm.motion.groundtruth import load_state
from ggm.motion.m1.fit import fit, grain_weights, ols_origin
from ggm.motion.m1.tables import face_rows, patch_rows, to_arrays, vanish_rows

REPO = Path(__file__).resolve().parents[3]
PLACEMENTS = (3, 4, 5)
NAMES = ("twin", "low_angle", "general")
TAU_S1 = 1.5e-3          # 1/um, S1 D3 off r 2 h on curved network faces at h 4
N_BOOT = 200
N_BOOT_SIDE = 100
SEED_OUT = 2026
UM = 1e-3


# ---------------------------------------------------------------------- data
def load(t2, mdir):
    states = [load_state(Path(t2) / f"t2_aniso_s{k}") for k in range(5)]
    F, V, P = [], [], []
    for s in PLACEMENTS:
        with open(Path(mdir) / f"meas_p{s}.pkl", "rb") as fh:
            m = pickle.load(fh)
        for rows, acc in ((face_rows(m, states), F), (vanish_rows(m, states), V),
                          (patch_rows(m, states), P)):
            for r in rows:
                r["placement"] = s
            acc.extend(rows)
    return states, to_arrays(F), to_arrays(V), to_arrays(P)


def nanmean2(a, b):
    return np.where(np.isfinite(a) & np.isfinite(b), 0.5 * (a + b),
                    np.where(np.isfinite(a), a, b))


def truth_reference(states):
    """T2's read-back: truth v against truth kappa per class, states 0-4."""
    X, Y, W, C, MG, G = [], [], [], [], [], []
    for st in states:
        f = st.faces
        vf = np.array(json.loads(st.notes)["face_curvature_valid_fraction"], float)
        ok = np.isfinite(f.curvature) & (vf >= 0.2) & (f.area >= 4 * UM ** 2)
        X.append(f.curvature[ok] * UM); Y.append(f.velocity[ok] / UM)
        W.append(f.area[ok] / UM ** 2); C.append(f.cls[ok])
        MG.append((f.M * f.gamma)[ok] / UM ** 2)
        G.append(f.pair[ok])
    return {k: np.concatenate(v) for k, v in
            dict(x=X, y=Y, w=W, cls=C, mg=MG, pair=G).items()}


def assigned(states, ref):
    pm = states[0].property_model
    model = [c["M_gamma"]["mean"] / UM ** 2 for c in pm["classes"]] + \
        [pm["background"]["M_gamma"]["mean"] / UM ** 2]
    eff = []
    for c in range(3):
        s = ref["cls"] == c
        wk = ref["w"][s] * ref["x"][s] ** 2
        eff.append(float(np.sum(wk * ref["mg"][s]) / np.sum(wk)))
    return np.array(model), np.array(eff)


# ---------------------------------------------------------------------- fitting jobs
def run_fit(spec, A, w):
    """One fit of a spec on arrays A (dict) with row weights w; returns m (3,) and extras."""
    kind = spec["kind"]
    if kind == "ols":
        return ols_origin(A[spec["x"]], A[spec["y"]], A["cls"], w * A.get("aw", 1.0)), {}
    r = fit(A[spec["x"]], A[spec["y"]], A["cls"], x2=A.get(spec.get("x2", ""), None),
            w=w, eiv=spec["eiv"], tau1=spec.get("tau1"), outlier=spec["outlier"],
            init=spec.get("init"))
    return r.m, dict(tau1=r.tau1, tau2=r.tau2, lam=r.lam, pi=r.pi, ok=r.ok)


def _boot_task(args):
    spec, A, seed_list, grains = args
    out = []
    for b in seed_list:
        w = A["w0"] * grain_weights(A["pair"], np.random.default_rng([77, b]), grains)
        m, _ = run_fit(spec, A, w)
        out.append((b, m))
    return out


def boot(pool, spec, A, n, grains):
    chunks = [list(range(i, n, 3)) for i in range(3)]
    res = {}
    for part in pool.map(_boot_task, [(spec, A, c, grains) for c in chunks]):
        res.update(dict(part))
    return np.array([res[b] for b in range(n)])


def summarise(name, m, B, model, ref_m, extra=None, group="headline"):
    """Rows: per class m with 95% interval, ratio to general with interval, errors."""
    rows = []
    ratio = m / m[2]
    Br = B / B[:, [2]] if len(B) else np.zeros((0, 3))
    for c in range(3):
        lo, hi = (np.nanpercentile(B[:, c], [2.5, 97.5]) if len(B) else (np.nan, np.nan))
        rlo, rhi = (np.nanpercentile(Br[:, c], [2.5, 97.5]) if len(B) else (np.nan, np.nan))
        rows.append(dict(
            group=group, arm=name, cls=NAMES[c], m_um2_per_min=m[c], m_lo=lo, m_hi=hi,
            ratio=ratio[c], ratio_lo=rlo, ratio_hi=rhi,
            ratio_assigned=model[c] / model[2],
            ratio_err=ratio[c] / (model[c] / model[2]) - 1,
            m_vs_truthfit=m[c] / ref_m[c] - 1 if ref_m is not None else np.nan,
            m_vs_assigned=m[c] / model[c] - 1,
            **({k: v for k, v in (extra or {}).items()})))
    return rows


def write_csv(path, rows):
    if not rows:
        return
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(path, "w", newline="") as fh:
        wr = csv.DictWriter(fh, keys, extrasaction="ignore")
        wr.writeheader()
        for r in rows:
            wr.writerow({k: (f"{v:.6g}" if isinstance(v, float) else v) for k, v in r.items()})


# ---------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--t2", default="runs/t2/aniso")
    ap.add_argument("--meas", default="runs/m1")
    ap.add_argument("--results", default=str(REPO / "docs/boundary_motion/results"))
    ap.add_argument("--boot", type=int, default=N_BOOT)
    ap.add_argument("--boot-side", type=int, default=N_BOOT_SIDE)
    args = ap.parse_args()
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    res = Path(args.results)
    res.mkdir(parents=True, exist_ok=True)
    states, F, V, P = load(args.t2, args.meas)
    nP = len(PLACEMENTS)
    grains = np.unique(np.concatenate([F["i"], F["j"]]))
    ref = truth_reference(states)
    model, eff = assigned(states, ref)
    summary = dict(assigned_model=model.tolist(), assigned_effective=eff.tolist())
    rows_fit, rows_cov, rows_surv, rows_int, rows_patch = [], [], [], [], []
    pool = Pool(3)

    # ---- truth reference (b), bootstrap over grains
    R = dict(x=ref["x"], y=ref["y"], cls=ref["cls"], pair=ref["pair"], w0=np.ones(len(ref["x"])),
             aw=ref["w"])
    spec_ref = dict(kind="ols", x="x", y="y")
    m_ref, _ = run_fit(spec_ref, R, R["w0"])
    B_ref = boot(pool, spec_ref, R, args.boot, np.unique(ref["pair"]))
    rows_fit += summarise("truth v vs truth kappa, states 0-4 (T2 read-back)", m_ref, B_ref,
                          model, m_ref, group="reference")
    summary["truth_fit"] = m_ref.tolist()
    summary["truth_fit_vs_assigned"] = (m_ref / model - 1).tolist()
    summary["truth_fit_vs_effective"] = (m_ref / eff - 1).tolist()

    # ---- rows, coverage
    F["x1"] = nanmean2(F["kap0"], F["kap1"])
    F["x2"] = nanmean2(F["mk0"], F["mk1"])
    F["y_mesh"] = F["d_mesh"] / F["dt"]
    F["y_d1"] = F["d_d1"] / F["dt"]
    F["y_true"] = F["t_disp"] / F["dt"]
    F["x_true"] = nanmean2(F["t_kap0"], F["t_kap1"])
    F["pair"] = np.c_[F["i"], F["j"]]
    F["w0"] = np.full(len(F["k"]), 1.0 / nP)
    F["aw"] = np.where(np.isfinite(F["t_area1"]), F["t_area1"], F["area"])
    both_disp = np.isfinite(F["y_mesh"]) & np.isfinite(F["y_d1"])
    inreg = np.isfinite(F["x1"]) & both_disp
    for c in list(range(3)) + [None]:
        for k in list(range(1, 5)) + [None]:
            s = both_disp.copy()
            if c is not None:
                s &= F["cls"] == c
            if k is not None:
                s &= F["k"] == k
            a = np.nan_to_num(F["aw"][s])
            si = s & inreg
            rows_cov.append(dict(cls=NAMES[c] if c is not None else "all",
                                 interval=k if k is not None else "all",
                                 face_intervals=int(s.sum() / nP),
                                 in_regime=int(si.sum() / nP),
                                 frac_count=si.sum() / max(s.sum(), 1),
                                 frac_area=np.nan_to_num(F["aw"][si]).sum() / max(a.sum(), 1e-30),
                                 both_states=int((si & np.isfinite(F["kap0"])
                                                  & np.isfinite(F["kap1"])).sum() / nP),
                                 with_mesh_companion=int((si & np.isfinite(F["x2"])).sum() / nP)))
    A = {k: v[inreg] for k, v in F.items()}
    summary["rows_in_regime_per_placement"] = int(inreg.sum() / nP)
    summary["rows_all_per_placement"] = int(both_disp.sum() / nP)

    # ---- headline and variants
    specs = {
        "mesh ray, mixture + EIV factor (headline)": dict(kind="mix", x="x1", x2="x2",
                                                         y="y_mesh", eiv="factor",
                                                         outlier=True),
        "D1 l1local, mixture + EIV factor": dict(kind="mix", x="x1", x2="x2", y="y_d1",
                                                 eiv="factor", outlier=True),
        "mesh ray, mixture + EIV tau S1": dict(kind="mix", x="x1", y="y_mesh", eiv="fixed",
                                               tau1=TAU_S1, outlier=True),
        "mesh ray, mixture, no EIV": dict(kind="mix", x="x1", y="y_mesh", eiv="none",
                                          outlier=True),
        "mesh ray, EIV factor, no background": dict(kind="mix", x="x1", x2="x2", y="y_mesh",
                                                    eiv="factor", outlier=False),
        "mesh ray, plain regression (OLS)": dict(kind="ols", x="x1", y="y_mesh"),
        "truth disp vs truth kappa, estimator rows and pairing": dict(kind="ols", x="x_true",
                                                                      y="y_true"),
        "truth disp vs D3 kappa, EIV factor": dict(kind="mix", x="x1", x2="x2", y="y_true",
                                                   eiv="factor", outlier=True),
        "mesh ray vs truth kappa (OLS)": dict(kind="ols", x="x_true", y="y_mesh"),
    }
    fits = {}
    for name, sp in specs.items():
        m, ex = run_fit(sp, A, A["w0"])
        if sp["kind"] == "mix":
            sp["init"] = fit(A[sp["x"]], A[sp["y"]], A["cls"], x2=A.get(sp.get("x2", ""), None),
                             w=A["w0"], eiv=sp["eiv"], tau1=sp.get("tau1"),
                             outlier=sp["outlier"])
        nb = args.boot if ("headline" in name or name.startswith("D1") or
                           name.startswith("truth disp vs truth")) else args.boot_side
        B = boot(pool, sp, A, nb, grains)
        fits[name] = (m, B, ex)
        rows_fit += summarise(name, m, B, model, m_ref, ex,
                              group="headline" if "headline" in name else "variant")
        print(name, np.round(m, 3), ex, flush=True)
    head = "mesh ray, mixture + EIV factor (headline)"
    m_h, B_h, ex_h = fits[head]

    # paired differences D1 - mesh (same draws)
    mD, BD, _ = fits["D1 l1local, mixture + EIV factor"]
    nb = min(len(BD), len(B_h))
    dr = (BD[:nb] / BD[:nb, [2]]) - (B_h[:nb] / B_h[:nb, [2]])
    summary["d1_minus_mesh_ratio"] = {NAMES[c]: [float((mD / mD[2] - m_h / m_h[2])[c]),
                                                 *np.percentile(dr[:, c], [2.5, 97.5]).tolist()]
                                      for c in range(2)}

    # ---- (c) injected outliers
    rng = np.random.default_rng(SEED_OUT)
    keys = np.unique(np.c_[A["k"], A["i"], A["j"]], axis=0)
    pick = keys[rng.random(len(keys)) < 0.05]
    pk = {tuple(x) for x in pick.tolist()}
    hit = np.array([(a, b, c) in pk for a, b, c in zip(A["k"], A["i"], A["j"])])
    ymax = 3 * np.nanpercentile(np.abs(A["y_mesh"]), 99)
    rnd = np.random.default_rng([SEED_OUT, 1]).uniform(-ymax, ymax, len(keys))
    lut = {tuple(x): rnd[q] for q, x in enumerate(keys.tolist())}
    Ao = dict(A)
    Ao["y_out"] = np.where(hit, [lut[(a, b, c)] for a, b, c in zip(A["k"], A["i"], A["j"])],
                           A["y_mesh"])
    out_rows = []
    for nm, outl in (("with background", True), ("without background", False)):
        sp0 = dict(kind="mix", x="x1", x2="x2", y="y_mesh", eiv="factor", outlier=outl)
        sp1 = dict(sp0, y="y_out")
        m0, _ = run_fit(sp0, Ao, Ao["w0"])
        m1, ex1 = run_fit(sp1, Ao, Ao["w0"])
        sp0["init"] = fit(Ao["x1"], Ao["y_mesh"], Ao["cls"], x2=Ao["x2"], w=Ao["w0"],
                          eiv="factor", outlier=outl)
        sp1["init"] = fit(Ao["x1"], Ao["y_out"], Ao["cls"], x2=Ao["x2"], w=Ao["w0"],
                          eiv="factor", outlier=outl)
        B0 = boot(pool, sp0, Ao, args.boot_side, grains)
        B1 = boot(pool, sp1, Ao, args.boot_side, grains)
        shift = (m1 / m1[2]) / (m0 / m0[2]) - 1
        Bs = (B1 / B1[:, [2]]) / (B0 / B0[:, [2]]) - 1
        for c in range(2):
            out_rows.append(dict(model=nm, cls=NAMES[c], faces_injected=int(hit.sum() / nP),
                                 rows=int(len(hit) / nP), ratio_clean=(m0 / m0[2])[c],
                                 ratio_injected=(m1 / m1[2])[c], shift=shift[c],
                                 shift_lo=np.percentile(Bs[:, c], 2.5),
                                 shift_hi=np.percentile(Bs[:, c], 97.5),
                                 pi_background=ex1.get("pi", np.nan),
                                 m_general_shift=m1[2] / m0[2] - 1))
        print("outliers", nm, np.round(shift, 4), flush=True)
    summary["outliers_injected_per_placement"] = int(hit.sum() / nP)

    # ---- (d) survival
    V["pair"] = np.c_[V["i"], V["j"]]
    V["w0"] = np.full(len(V["k"]), 1.0 / nP)
    okv = np.isfinite(V["t_life"]) & (V["t_life"] > 0) & np.isfinite(V["d_d1"])
    V["y_naive"] = V["d_d1"] / V["dt"]
    V["y_surv"] = np.where(okv, V["d_d1"] / np.where(okv, V["t_life"], 1), np.nan)
    V["x1_naive"] = V["kap0"]
    V["x1_surv"] = 2 * V["kap0"]
    summary["vanish_rows_per_placement"] = int(okv.sum() / nP)
    summary["vanish_rows_in_regime_per_placement"] = int((okv & np.isfinite(V["kap0"])).sum()
                                                         / nP)
    summary["vanish_t_life_over_dt_median"] = float(np.median(V["t_life"][okv] / V["dt"][okv]))

    def stack(parts):
        keys_ = ["x", "y", "cls", "pair", "w0", "aw", "short"]
        return {k: np.concatenate([p[k] for p in parts]) for k in keys_}

    # truth-curvature (oracle) demonstration: isolates the survival term from coverage
    sv = dict(x=F["x_true"], y=F["y_d1"], cls=F["cls"], pair=F["pair"], w0=F["w0"],
              aw=np.nan_to_num(F["aw"]), short=np.zeros(len(F["k"]), bool))
    vv = okv & np.isfinite(V["t_kap0"])
    van_naive = dict(x=V["t_kap0"][vv], y=V["y_naive"][vv], cls=V["cls"][vv],
                     pair=V["pair"][vv], w0=V["w0"][vv], aw=V["t_area0"][vv],
                     short=np.ones(vv.sum(), bool))
    van_surv = dict(van_naive, x=2 * V["t_kap0"][vv], y=V["y_surv"][vv])
    # post hoc (chosen after the pre-registered term failed): constant area and speed until
    # the face vanishes, v0 = net / (a0 t_life) = d1 / (3 t_life)
    van_const = dict(van_naive, y=V["d_d1"][vv] / (3 * V["t_life"][vv]))
    # reference: truth instantaneous v at k - 1 against truth kappa, all faces and survivors
    Xa, Ya, Ca, Wa, Pa, Sa = [], [], [], [], [], []
    for k in range(1, 5):
        f0 = states[k - 1].faces
        p1 = {tuple(p) for p in states[k].faces.pair.tolist()}
        surv = np.array([tuple(p) in p1 for p in f0.pair.tolist()])
        ok = np.isfinite(f0.curvature)
        Xa.append(f0.curvature[ok] * UM); Ya.append(f0.velocity[ok] / UM); Ca.append(f0.cls[ok])
        Wa.append(f0.area[ok] / UM ** 2); Pa.append(f0.pair[ok]); Sa.append(~surv[ok])
    TR = dict(x=np.concatenate(Xa), y=np.concatenate(Ya), cls=np.concatenate(Ca),
              aw=np.concatenate(Wa), pair=np.concatenate(Pa), short=np.concatenate(Sa))
    TR["w0"] = np.ones(len(TR["x"]))
    cases = {
        "truth inst., all faces at k-1": (TR, None),
        "truth inst., survivors at k-1": (TR, ~TR["short"]),
        "truth inst., short-lived at k-1": (TR, TR["short"]),
        "D1, truth kappa: survivors only (dropped)": (stack([sv]), None),
        "D1, truth kappa: + short-lived, uncensored d/dt": (stack([sv, van_naive]), None),
        "D1, truth kappa: + short-lived, survival term": (stack([sv, van_surv]), None),
        "D1, truth kappa: short-lived only, uncensored": (stack([van_naive]), None),
        "D1, truth kappa: short-lived only, survival term": (stack([van_surv]), None),
        "D1, truth kappa: + short-lived, constant-rate term (post hoc)":
            (stack([sv, van_const]), None),
        "D1, truth kappa: short-lived only, constant-rate term (post hoc)":
            (stack([van_const]), None),
    }
    surv_m = {}
    for nm, (D, sel) in cases.items():
        DD = {k: (v[sel] if sel is not None else v) for k, v in D.items()}
        sp = dict(kind="ols", x="x", y="y")
        m, _ = run_fit(sp, DD, DD["w0"])
        B = boot(pool, sp, DD, args.boot_side, np.unique(DD["pair"]))
        surv_m[nm] = (m, B)
        for c in range(3):
            rows_surv.append(dict(case=nm, cls=NAMES[c], rows=int((DD["cls"] == c).sum()),
                                  m_um2_per_min=m[c],
                                  m_lo=np.nanpercentile(B[:, c], 2.5),
                                  m_hi=np.nanpercentile(B[:, c], 97.5)))
        print("survival", nm, np.round(m, 3), flush=True)
    # in-regime estimator fit with survival rows (D3 curvature): coverage is the limit
    vr = okv & np.isfinite(V["kap0"])
    for nm, xs, ys in (("D1, D3 kappa, in regime: survivors only", None, None),
                       ("D1, D3 kappa, in regime: + survival rows", "x1_surv", "y_surv")):
        parts = [dict(x=A["x1"], y=A["y_d1"], cls=A["cls"], pair=A["pair"], w0=A["w0"],
                      aw=np.nan_to_num(A["aw"]), short=np.zeros(len(A["k"]), bool))]
        if xs:
            parts.append(dict(x=V[xs][vr], y=V[ys][vr], cls=V["cls"][vr], pair=V["pair"][vr],
                              w0=V["w0"][vr], aw=V["area"][vr], short=np.ones(vr.sum(), bool)))
        DD = stack(parts)
        sp = dict(kind="mix", x="x", y="y", eiv="none", outlier=True)
        m, _ = run_fit(sp, DD, DD["w0"])
        for c in range(3):
            rows_surv.append(dict(case=nm, cls=NAMES[c], rows=int((DD["cls"] == c).sum() / nP),
                                  m_um2_per_min=m[c], m_lo=np.nan, m_hi=np.nan))

    # ---- per interval
    for k in range(1, 5):
        s = A["k"] == k
        Ak = {kk: v[s] for kk, v in A.items()}
        sp = dict(specs[head])
        sp.pop("init", None)
        m, ex = run_fit(sp, Ak, Ak["w0"])
        sp["init"] = fit(Ak["x1"], Ak["y_mesh"], Ak["cls"], x2=Ak["x2"], w=Ak["w0"],
                         eiv="factor", outlier=True)
        B = boot(pool, sp, Ak, args.boot_side, grains)
        rows_int += summarise(f"interval {k}", m, B, model, m_ref,
                              dict(ex, rows=int(s.sum() / nP)), group="per-interval")
        print("interval", k, np.round(m, 3), flush=True)
    rows_int += [dict(r, group="pooled") for r in summarise("pooled", m_h, B_h, model, m_ref,
                                                            ex_h)]

    # ---- faces against patches (D1 displacement on both units)
    P["pair"] = np.c_[P["i"], P["j"]]
    P["w0"] = np.full(len(P["k"]), 1.0 / nP)
    P["x1"] = nanmean2(P["kap0"], P["kap1"])
    P["x2"] = nanmean2(P["mk0"], P["mk1"])
    P["y_d1"] = P["d_d1"] / P["dt"]
    pk_faces = {(a, b, c, d) for a, b, c, d in zip(P["placement"], P["k"], P["i"], P["j"])}
    sF = np.array([(a, b, c, d) in pk_faces for a, b, c, d in
                   zip(A["placement"], A["k"], A["i"], A["j"])])
    AF = {k: v[sF] for k, v in A.items()}
    for unit, D in (("faces (same faces as patches)", AF), ("patches (4 h cells)", P)):
        sp = dict(kind="mix", x="x1", x2="x2", y="y_d1", eiv="factor", outlier=True)
        m, ex = run_fit(sp, D, D["w0"])
        sp["init"] = fit(D["x1"], D["y_d1"], D["cls"], x2=D["x2"], w=D["w0"], eiv="factor",
                         outlier=True)
        B = boot(pool, sp, D, args.boot_side, grains)
        rr = summarise(unit, m, B, model, m_ref, dict(ex, rows=int(len(D["k"]) / nP)),
                       group="unit")
        for r in rr:
            r["ratio_ci_width"] = r["ratio_hi"] - r["ratio_lo"]
            r["m_ci_width_rel"] = (r["m_hi"] - r["m_lo"]) / r["m_um2_per_min"]
        rows_patch += rr
        print(unit, np.round(m, 3), flush=True)
    pool.close()

    # ---- write
    write_csv(res / "m1_t2_fits.csv", rows_fit)
    write_csv(res / "m1_t2_coverage.csv", rows_cov)
    write_csv(res / "m1_t2_outliers.csv", out_rows)
    write_csv(res / "m1_t2_survival.csv", rows_surv)
    write_csv(res / "m1_t2_intervals.csv", rows_int)
    write_csv(res / "m1_t2_units.csv", rows_patch)
    summary["headline"] = dict(m=m_h.tolist(), ratio=(m_h / m_h[2]).tolist(), **ex_h)
    (res / "m1_t2_summary.json").write_text(json.dumps(summary, indent=1, default=float) + "\n")
    with open(Path(args.meas) / "analysis.pkl", "wb") as fh:
        pickle.dump(dict(A=A, F=F, V=V, P=P, ref=ref, fits={k: (v[0], v[1]) for k, v in
                                                            fits.items()},
                         surv=surv_m, model=model, m_ref=m_ref), fh)
    print(json.dumps(summary, indent=1, default=float))


if __name__ == "__main__":
    main()
