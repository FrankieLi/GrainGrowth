"""T3b grader (frozen in phase 1 with frozen_config.json, before any measurement of A, B, C).

Truth (config `truth`): per realization and window, the simulation's truth-fit class slope
m_fit: weighted least squares through the origin of face velocity on face curvature, area
weights, faces with finite curvature, curvature valid fraction >= 0.2 and area >= 64 um^2,
over the window's states (run_t2.mobility_rows; for A and B the main window must reproduce
results/t3a_<tag>_mobility.csv). C is classed with A's labels.

Estimates: the frozen M1c headline of analyse_t3b.py m1c (t3b_<tag>_<window>_m1c_summary.json
and _fits.csv), the D6 summaries of analyse_t3b.py d6 (informational).

Clauses (config `judging`, bands `bands`):
(b1) runnable: bit-identity (results/t3b_bitid.json), smoke test complete under the mesher
     timeout with peak memory <= 8 GB per process (runs/t3b/smoke/m1c_placements_used.json);
(b2) A main window: |m / m_fit - 1| <= abs per class; twin ratio within twin_ratio; low-angle
     ratio within low_angle_ratio (ratio = class over general, estimate over truth-fit);
(b3) B, the same;
(b4) C null: C's estimated twin and low-angle ratios within c_null_ratio of C's truth-fit
     ratios (A's labels);
(b5) D6 informational: median (k_est - k_true) / assigned within d6_median.
Reported, not graded: interval 0-1 (start window) with the same bands, A/C class ratios
(estimate and truth), against assigned with the truth's own bias, A-vs-B spread, matched-row
truth, bootstrap intervals.

Outputs: docs/boundary_motion/results/t3b_grades.csv, t3b_truth.csv, t3b_summary.json.

    uv run --group dev python -W ignore scripts/boundary_motion/t3b/grade_t3b.py
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(HERE.parent / "t2"))

from ggm.motion.t3 import t3b as T  # noqa: E402

UM = 1e-3
NAMES = ("twin", "low_angle", "general")
TAGS = ("A", "B", "C")


def slope0(y, x, w):
    return float((w * x * y).sum() / (w * x * x).sum()) if len(x) else float("nan")


def truth_fit(cfg, tag, ks, sdir=None):
    """Per class (and all): truth-fit slope (um^2/min), faces, assigned (area-weighted K^2)."""
    tr = cfg["truth"]
    model = json.loads((ROOT / cfg["class_model"]).read_text())
    sdir = sdir or ROOT / cfg["states_dir"][tag]
    V, K, W, C, Mm = [], [], [], [], []
    for k in ks:
        st = T.load_t3_state(T.state_path(sdir, cfg["state_prefix"][tag], k), model=model)
        f = st.faces
        vf = T.valid_fraction(st)
        ok = np.isfinite(f.curvature) & (vf >= tr["min_valid"]) \
            & (f.area >= tr["min_area_um2"] * UM ** 2)
        V.append(f.velocity[ok]); K.append(f.curvature[ok]); W.append(f.area[ok])
        C.append(f.cls[ok]); Mm.append((f.M * f.gamma)[ok])
    V, K, W, C, Mm = map(np.concatenate, (V, K, W, C, Mm))
    out = {}
    for c, nm in list(enumerate(NAMES)) + [(None, "all")]:
        s = np.ones(len(V), bool) if c is None else C == c
        ma = float((W[s] * K[s] ** 2 * Mm[s]).sum() / (W[s] * K[s] ** 2).sum()) / UM ** 2
        out[nm] = dict(m_fit=slope0(V[s], K[s], W[s]) / UM ** 2, faces=int(s.sum()),
                       m_assigned=ma)
    return out


def check_csv(tag, tf):
    p = ROOT / "docs" / "boundary_motion" / "results" / f"t3a_{tag}_mobility.csv"
    if not p.exists():
        return None
    rows = {r["name"]: r for r in csv.DictReader(open(p)) if r["group"] in ("class", "all")}
    dev = {nm: abs(tf[nm]["m_fit"] / float(rows[nm]["m_fit_um2_per_min"]) - 1)
           for nm in NAMES + ("all",) if nm in rows}
    nf = {nm: tf[nm]["faces"] == int(rows[nm]["faces"]) for nm in dev}
    return dict(max_rel_dev=max(dev.values()), faces_equal=all(nf.values()))


def load_m1c(tag, wname):
    d = ROOT / "runs" / "t3b" / tag / "results"
    p = d / f"t3b_{tag}_{wname}_m1c_summary.json"
    if not p.exists():
        return None
    s = json.loads(p.read_text())
    fits = list(csv.DictReader(open(d / f"t3b_{tag}_{wname}_m1c_fits.csv")))
    head = [r for r in fits if r["group"] == "headline"]
    ci = {r["cls"]: (float(r["m_lo"]), float(r["m_hi"]), float(r["ratio_lo"]),
                     float(r["ratio_hi"])) for r in head}
    return dict(m=np.array(s["headline"]["m"]), matched=np.array(s["matched_truth"]),
                readback=np.array(s["readback_truth"]), ci=ci,
                rows=s.get("rows_fitted_per_placement"), placements=s.get("placements"),
                pi=s["headline"].get("pi"), boot_failed=s["headline"].get("boot_failed"),
                clauses_m1c={k: v for k, v in s.get("clauses", {}).items() if k != "f"})


def assigned_of(tag, cfg):
    """Assigned class M gamma (um^2/min): the T2 model's class means for A and B, 1 for C."""
    if tag == "C":
        return np.ones(3)
    m = json.loads((ROOT / cfg["class_model"]).read_text())
    return np.array([c["M_gamma"]["mean"] for c in m["classes"]]
                    + [m["background"]["M_gamma"]["mean"]]) / UM ** 2


def band_rows(tag, wname, est, tf, cfg, graded):
    b = cfg["bands"]
    mf = np.array([tf[nm]["m_fit"] for nm in NAMES])
    m = est["m"]
    rows = []
    for c, nm in enumerate(NAMES):
        e = m[c] / mf[c] - 1
        rows.append(dict(tag=tag, window=wname, quantity=f"abs {nm}", estimate=m[c],
                         truth_fit=mf[c], err=e, band=b["abs"],
                         pass_=bool(abs(e) <= b["abs"]), graded=graded and tag != "C",
                         ci_lo=est["ci"][nm][0] / mf[c] - 1, ci_hi=est["ci"][nm][1] / mf[c] - 1,
                         matched_truth=est["matched"][c],
                         err_vs_matched=m[c] / est["matched"][c] - 1))
    for c, nm, bk in ((0, "twin", "twin_ratio"), (1, "low_angle", "low_angle_ratio")):
        re_, rt = m[c] / m[2], mf[c] / mf[2]
        band = b["c_null_ratio"] if tag == "C" else b[bk]
        e = re_ / rt - 1
        rows.append(dict(tag=tag, window=wname, quantity=f"ratio {nm}", estimate=re_,
                         truth_fit=rt, err=e, band=band, pass_=bool(abs(e) <= band),
                         graded=graded, ci_lo=est["ci"][nm][2] / rt - 1,
                         ci_hi=est["ci"][nm][3] / rt - 1,
                         matched_truth=est["matched"][c] / est["matched"][2],
                         err_vs_matched=re_ / (est["matched"][c] / est["matched"][2]) - 1))
    return rows


def write_csv(path, rows):
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(path, "w", newline="") as fh:
        wr = csv.DictWriter(fh, keys)
        wr.writeheader()
        for r in rows:
            wr.writerow({k: (f"{v:.6g}" if isinstance(v, (float, np.floating)) else v)
                         for k, v in r.items()})


def b1(cfg):
    out = {}
    bp = ROOT / "docs" / "boundary_motion" / "results" / "t3b_bitid.json"
    out["bit_identity"] = json.loads(bp.read_text())["all_identical"] if bp.exists() else None
    sp = ROOT / "runs" / "t3b" / "smoke" / "m1c_placements_used.json"
    if sp.exists():
        s = json.loads(sp.read_text())
        pk = max(max(v["peak_gb_self"], v["peak_gb_mesher"]) for v in s["info"].values())
        out.update(smoke_used=s["used"], smoke_failed=list(s["failed"]),
                   smoke_timeout_s=s["mesher_timeout_s"], smoke_peak_gb=pk,
                   smoke_complete=not s["failed"] and len(s["used"]) > 0)
        out["pass_"] = bool(out["bit_identity"] and out["smoke_complete"] and pk <= 8.0
                            and s["mesher_timeout_s"] == cfg["mesher_timeout_s"])
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=Path, default=HERE / "frozen_config.json")
    ap.add_argument("--results", type=Path, default=ROOT / "docs" / "boundary_motion" /
                    "results")
    ap.add_argument("--tags", nargs="*", default=list(TAGS))
    args = ap.parse_args()
    cfg = json.loads(args.config.read_text())
    summ = dict(config=str(args.config.relative_to(ROOT)), b1=b1(cfg), truth={}, est={},
                clauses={})
    trows, grows = [], []
    est = {}
    tfs = {}
    for tag in args.tags:
        for wname, win in cfg["windows"].items():
            if wname not in ("main", "start"):
                continue
            try:
                tf = truth_fit(cfg, tag, win["states"])
            except FileNotFoundError:          # throwaway smoke states: window not run
                continue
            tfs[(tag, wname)] = tf
            if wname == "main" and tag in ("A", "B"):
                chk = check_csv(tag, tf)
                summ.setdefault("truth_csv_check", {})[tag] = chk
                if chk and (chk["max_rel_dev"] > 1e-6 or not chk["faces_equal"]):
                    sys.exit(f"truth fit of {tag} does not reproduce t3a_{tag}_mobility.csv: "
                             f"{chk}")
            for nm in NAMES + ("all",):
                asg_c = dict(zip(NAMES, assigned_of(tag, cfg))).get(nm, np.nan)
                trows.append(dict(tag=tag, window=wname, cls=nm, **tf[nm],
                                  assigned_class_mean=asg_c,
                                  truth_bias=tf[nm]["m_fit"] / asg_c))
            summ["truth"][f"{tag}_{wname}"] = tf
            e = load_m1c(tag, wname)
            if e is None:
                continue
            est[(tag, wname)] = e
            graded = bool(win["graded"])
            grows += band_rows(tag, wname, e, tf, cfg, graded)
            asg = assigned_of(tag, cfg)
            summ["est"][f"{tag}_{wname}"] = dict(
                m=e["m"].tolist(), ratio=(e["m"] / e["m"][2]).tolist(),
                vs_assigned=(e["m"] / asg - 1).tolist(),
                truth_vs_assigned=(np.array([tf[nm]["m_fit"] for nm in NAMES]) / asg - 1
                                   ).tolist(),
                matched=e["matched"].tolist(), readback=e["readback"].tolist(),
                rows_per_placement=e["rows"], placements=e["placements"], pi=e["pi"],
                boot_failed=e["boot_failed"], m1c_clauses=e["clauses_m1c"])
    # A / C class ratios (bias cancels) and the A-vs-B spread
    for wname in ("main", "start"):
        if ("A", wname) in est and ("C", wname) in est:
            ea, ec = est[("A", wname)]["m"], est[("C", wname)]["m"]
            ta = np.array([tfs[("A", wname)][nm]["m_fit"] for nm in NAMES])
            tc = np.array([tfs[("C", wname)][nm]["m_fit"] for nm in NAMES])
            asg = assigned_of("A", cfg)
            summ[f"A_over_C_{wname}"] = {nm: dict(estimate=ea[c] / ec[c], truth=ta[c] / tc[c],
                                                  assigned=asg[c],
                                                  err_vs_truth=(ea[c] / ec[c]) / (ta[c] / tc[c])
                                                  - 1, err_vs_assigned=ea[c] / ec[c] / asg[c]
                                                  - 1)
                                         for c, nm in enumerate(NAMES)}
            for c, nm in enumerate(NAMES):
                grows.append(dict(tag="A/C", window=wname, quantity=f"A/C {nm}",
                                  estimate=ea[c] / ec[c], truth_fit=ta[c] / tc[c],
                                  err=(ea[c] / ec[c]) / (ta[c] / tc[c]) - 1, band=np.nan,
                                  pass_="", graded=False))
        if ("A", wname) in est and ("B", wname) in est:
            ra = {r["quantity"]: r["err"] for r in grows if r["tag"] == "A"
                  and r["window"] == wname}
            rb = {r["quantity"]: r["err"] for r in grows if r["tag"] == "B"
                  and r["window"] == wname}
            summ[f"A_minus_B_err_{wname}"] = {q: ra[q] - rb[q] for q in ra if q in rb}
    # D6 (informational)
    d6 = {}
    for tag in args.tags:
        p = ROOT / "runs" / "t3b" / tag / "results" / f"t3b_{tag}_d6_summary.json"
        if p.exists():
            d6[tag] = json.loads(p.read_text())
            for wname in ("main", "start"):
                if wname in d6[tag]:
                    v = d6[tag][wname]
                    grows.append(dict(tag=tag, window=wname, quantity="D6 median over assigned",
                                      estimate=v["over_assigned_median"], truth_fit=0.0,
                                      err=v["over_assigned_median"],
                                      band=cfg["bands"]["d6_median"],
                                      pass_=bool(abs(v["over_assigned_median"])
                                                 <= cfg["bands"]["d6_median"]),
                                      graded=False))
    summ["d6"] = d6
    # clauses
    def clause(tag):
        r = [g for g in grows if g["tag"] == tag and g["window"] == "main"
             and g["quantity"].startswith(("abs", "ratio"))]
        if tag == "C":
            r = [g for g in r if g["quantity"].startswith("ratio")]
        return dict(items={g["quantity"]: dict(err=g["err"], band=g["band"], pass_=g["pass_"])
                           for g in r}, pass_=bool(r) and all(g["pass_"] for g in r)) if r \
            else None
    summ["clauses"] = dict(b1=summ["b1"].get("pass_"), b2=clause("A"), b3=clause("B"),
                           b4=clause("C"),
                           b5={t: d6[t]["main"]["over_assigned_median"] for t in d6
                               if "main" in d6[t]})
    args.results.mkdir(parents=True, exist_ok=True)
    write_csv(args.results / "t3b_truth.csv", trows)
    if grows:
        write_csv(args.results / "t3b_grades.csv", grows)
    (args.results / "t3b_summary.json").write_text(json.dumps(summ, indent=1, default=float)
                                                  + "\n")
    print(json.dumps(summ["clauses"], indent=1, default=float))


if __name__ == "__main__":
    main()
