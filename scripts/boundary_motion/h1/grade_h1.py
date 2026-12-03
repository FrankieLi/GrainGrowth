"""H1: grade the held-out test (PLAN H1, clauses h1-h4) from the outputs of the frozen M1c and
D6 configurations on the new T2 realization, beside the scored (old) realization.

Inputs (old): docs/boundary_motion/results/t2_aniso_*.csv, m1c_t2_summary.json,
d6_t2_summary.json, runs/d6/t2_truth.pkl, runs/h1/d6_sweep/sweep_old.csv.
Inputs (new): runs/h1/t2_results/t2_aniso_*.csv, results/h1_m1c_t2_summary.json,
results/h1_d6_t2_summary.json, runs/h1/d6/t2_truth.pkl, runs/h1/d6_sweep/sweep_new.csv.
Outputs: results/h1_gsim.csv, h1_grades.csv, h1_d6_sweep.csv, h1_summary.json.

Tolerances of (h1), set before the new run finished (D-20261130-N135): grains 100 to 500 in
every state; class slopes within 10% of assigned and of the all-face slope (T2 G-sim); network
Herring bins within 2 deg; angle mean within 1 deg of 120; aniso MS (isotropic form on the
truth operator, per grain state, R_eq >= 5 h, |D| >= 0.1 x 8 pi R_eq) median against the
assigned area mix within 5 points of the old realization; v dt / h in 0.95 to 1.05; no kernel
triangle violations.

    uv run --group dev python scripts/boundary_motion/h1/grade_h1.py
"""
from __future__ import annotations

import csv
import json
import math
import pickle
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[3]
RES = REPO / "docs/boundary_motion/results"
RUNS = REPO / "runs"
NAMES = ("twin", "low_angle", "general")
ASSIGNED = (0.45, 0.60, 1.0)


def rcsv(p):
    with open(p) as fh:
        rows = list(csv.DictReader(fh))
    for r in rows:
        for k, v in r.items():
            try:
                r[k] = float(v)
            except (TypeError, ValueError):
                pass
    return rows


def wcsv(p, rows):
    keys = list(rows[0])
    for r in rows[1:]:
        keys += [k for k in r if k not in keys]
    with open(p, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        for r in rows:
            w.writerow({k: (f"{v:.6g}" if isinstance(v, float) else v) for k, v in r.items()})


def ms_aniso(truth_pkl, h_um=4.0):
    """Isotropic MS form on the truth operator against the faces' assigned area mix."""
    from ggm.motion import d6
    tr = pickle.loads(Path(truth_pkl).read_bytes())
    e, gid = [], []
    for t in tr:
        D = d6.ms_driving(t["two_pi_L"], t["E"])
        R = (3 * t["V"] / (4 * np.pi)) ** (1 / 3)
        k = -t["rate"] / D
        ok = (np.isfinite(k) & np.isfinite(t["mg_assigned"]) & (R >= 5 * h_um * 1e-3)
              & (np.abs(D) >= 0.1 * 8 * np.pi * R))
        e.append(k[ok] / t["mg_assigned"][ok] - 1)
        gid.append(t["grain_id"][ok])
    e, gid = np.concatenate(e), np.concatenate(gid)
    # bootstrap over grains (all states of a grain together), added after the new run
    rng = np.random.default_rng(0)
    ids = np.unique(gid)
    by = {i: e[gid == i] for i in ids}
    bs = [np.median(np.concatenate([by[i] for i in rng.choice(ids, len(ids))]))
          for _ in range(1000)]
    return dict(n=int(len(e)), grains=int(len(ids)), median=float(np.median(e)),
                median_ci=[float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))],
                iqr=[float(np.percentile(e, 25)), float(np.percentile(e, 75))])


def t2_block(R, prefix, truth_pkl, run_json):
    st = rcsv(R / f"{prefix}_states.csv")
    mob = rcsv(R / f"{prefix}_mobility.csv")
    her = rcsv(R / f"{prefix}_herring.csv")
    info = json.loads(Path(run_json).read_text())
    cls = {r["name"]: r for r in mob if r["group"] == "class"}
    allr = [r for r in mob if r["group"] == "all"][0]["ratio"]
    bins = [r for r in her if not (r["expected_lo"] == 90 and r["expected_hi"] == 160)]
    tot = [r for r in her if r["expected_lo"] == 90 and r["expected_hi"] == 160][0]
    return dict(
        grains=[int(s["grains"]) for s in st],
        ms=ms_aniso(truth_pkl),
        angle_mean_worst=max(abs(s["angle_mean"] - 120) for s in st),
        angle_rms_dev=[s["angle_rms_dev"] for s in st],
        herring_bin_worst=max(abs(r["error_deg"]) for r in bins),
        herring_bins=[r["error_deg"] for r in bins],
        herring_std=tot["measured_std"], herring_angles=int(tot["angles"]),
        class_ratio={k: v["ratio"] for k, v in cls.items()},
        class_rel={k: v["ratio"] / allr for k, v in cls.items()},
        class_faces={k: int(v["faces"]) for k, v in cls.items()},
        all_ratio=allr,
        null_ratio=[r for r in mob if r["group"] == "null"][0]["ratio"],
        law_slope=[s["law_slope"] for s in st],
        vdt=[s["rms_disp_um"] / 4 for s in st[1:]],
        volume_rel=max(abs(s["volume_sum_rel_err"]) for s in st),
        swept_unassigned=max(s["swept_unassigned_rel"] for s in st),
        triangle=int(sum(s["triangle_violations"] for s in st)),
        vanish_grains=[int(s["grain_vanish"]) for s in st[1:]],
        vanish_faces=[int(s["face_vanish"]) for s in st[1:]],
        size_cv=[s["size_cv"] for s in st],
        pair_class_fractions=info["pair_class_fractions"],
        pairs_clipped_frac=info["pairs_clipped"] / info["pairs_total"],
        steps=info["steps"], relaxed_steps=info["relaxed_steps"])


def fmt_list(x, nd=3):
    return " / ".join(f"{v:.{nd}f}" if isinstance(v, float) else str(v) for v in x)


def gsim_rows(o, n):
    rows = []

    def add(clause, old, new, tol, ok_old, ok_new):
        rows.append(dict(clause=clause, old=old, new=new, tolerance=tol,
                         old_status="met" if ok_old else "fails",
                         new_status="met" if ok_new else "fails"))

    g = lambda b: all(100 <= x <= 500 for x in b["grains"])
    add("grains 100 to 500", fmt_list(o["grains"]), fmt_list(n["grains"]), "every state",
        g(o), g(n))
    add("aniso MS median vs assigned mix", f"{o['ms']['median']:+.3f} (n {o['ms']['n']})",
        f"{n['ms']['median']:+.3f} (n {n['ms']['n']})", "within 0.05 of old", True,
        abs(n["ms"]["median"] - o["ms"]["median"]) <= 0.05)
    ci = lambda b: f"[{b['ms']['median_ci'][0]:+.3f}, {b['ms']['median_ci'][1]:+.3f}]"
    add("aniso MS median, 95% (grain bootstrap, post hoc)", ci(o), ci(n), "reported", True,
        True)
    add("aniso MS IQR", fmt_list(o["ms"]["iqr"]), fmt_list(n["ms"]["iqr"]), "reported",
        True, True)
    add("angle mean, worst |mean - 120| (deg)", f"{o['angle_mean_worst']:.3f}",
        f"{n['angle_mean_worst']:.3f}", "1 deg", o["angle_mean_worst"] <= 1,
        n["angle_mean_worst"] <= 1)
    add("Herring network, worst bin (deg)", f"{o['herring_bin_worst']:.2f}",
        f"{n['herring_bin_worst']:.2f}", "2 deg", o["herring_bin_worst"] <= 2,
        n["herring_bin_worst"] <= 2)
    add("Herring network, sd (deg)", f"{o['herring_std']:.2f} ({o['herring_angles']})",
        f"{n['herring_std']:.2f} ({n['herring_angles']})", "reported", True, True)
    cr = lambda b: all(abs(v - 1) <= 0.10 for v in b["class_ratio"].values())
    add("class slopes / assigned", fmt_list(list(o["class_ratio"].values())),
        fmt_list(list(n["class_ratio"].values())), "within 10%", cr(o), cr(n))
    rr = lambda b: all(abs(v - 1) <= 0.10 for v in b["class_rel"].values())
    add("class slopes / all-face slope", fmt_list(list(o["class_rel"].values())),
        fmt_list(list(n["class_rel"].values())), "within 10%", rr(o), rr(n))
    add("null (one mobility) RMS ratio", f"{o['null_ratio']:.3f}", f"{n['null_ratio']:.3f}",
        "reported (> 1: contrast visible)", o["null_ratio"] > 1, n["null_ratio"] > 1)
    vd = lambda b: all(0.95 <= v <= 1.05 for v in b["vdt"])
    add("v dt / h", fmt_list(o["vdt"]), fmt_list(n["vdt"]), "0.95 to 1.05", vd(o), vd(n))
    add("kernel triangle violations", str(o["triangle"]), str(n["triangle"]), "0",
        o["triangle"] == 0, n["triangle"] == 0)
    add("volume sum rel. error", f"{o['volume_rel']:.2g}", f"{n['volume_rel']:.2g}",
        "round-off (as T2)", True, n["volume_rel"] < 1e-6)
    add("pair classes twin / low / general",
        fmt_list(list(o["pair_class_fractions"].values())),
        fmt_list(list(n["pair_class_fractions"].values())), "reported", True, True)
    add("grains vanishing per interval", fmt_list(o["vanish_grains"]),
        fmt_list(n["vanish_grains"]), "reported", True, True)
    add("size CV", fmt_list(o["size_cv"]), fmt_list(n["size_cv"]), "reported", True, True)
    return rows


def m1c_block(s):
    c = s["clauses"]
    mt = s["matched_truth"]
    h = s["headline"]["m"]
    f_all = [r for r in c["f"] if r["subset"] == "all" and r["arm"] == "mesh_piece"][0]
    return dict(
        matched_truth=mt, readback=s["readback_truth"], m=h, ratio=s["headline"]["ratio"],
        abs_err={n: h[i] / mt[i] - 1 for i, n in enumerate(NAMES)},
        b=c["b"], a=c["a"], d=c["d"], g=c["g"], f_slope=f_all["slope"],
        f_ci=[f_all["slope_lo"], f_all["slope_hi"]], f_far=f_all["far_3h_rows"],
        f_rows=c["f"], placements=s["placements"], coverage=s["coverage"])


def grade_rows(mo, mn, do, dn, swo, swn):
    rows = []

    def add(clause, item, old, new, rule, ok_old, ok_new):
        rows.append(dict(clause=clause, item=item, old=old, new=new, rule=rule,
                         old_pass=bool(ok_old), new_pass=bool(ok_new)))

    for i, nm in enumerate(NAMES):
        eo, en = mo["abs_err"][nm], mn["abs_err"][nm]
        add("h2", f"{nm} M gamma vs matched-row truth", eo, en, "within +-10%",
            abs(eo) <= 0.10, abs(en) <= 0.10)
    for i, nm in enumerate(NAMES[:2]):
        ro, rn = mo["a"][nm]["ratio_err"], mn["a"][nm]["ratio_err"]
        if nm == "twin":
            add("h2", "twin ratio vs assigned", ro, rn, "-25% to -5%", -0.25 <= ro <= -0.05,
                -0.25 <= rn <= -0.05)
        else:
            add("h2", "low-angle ratio vs assigned", ro, rn, "within +-10%", abs(ro) <= 0.10,
                abs(rn) <= 0.10)
    for nm in NAMES[:2]:
        a_o, a_n = mo["a"][nm], mn["a"][nm]
        add("h3 (a)", f"{nm} ratio err [95%]",
            f"{a_o['ratio_err']:+.3f} [{a_o['lo']:+.3f}, {a_o['hi']:+.3f}]",
            f"{a_n['ratio_err']:+.3f} [{a_n['lo']:+.3f}, {a_n['hi']:+.3f}]",
            "point within 10%, interval inside 15%",
            a_o["pass_point"] and a_o["pass_interval"], a_n["pass_point"] and a_n["pass_interval"])
    for nm in NAMES:
        b_o, b_n = mo["b"][nm], mn["b"][nm]
        add("h3 (b)", f"{nm} vs matched truth [95%]",
            f"{b_o['err']:+.3f} [{b_o['lo']:+.3f}, {b_o['hi']:+.3f}]",
            f"{b_n['err']:+.3f} [{b_n['lo']:+.3f}, {b_n['hi']:+.3f}]", "within 15%",
            b_o["pass_point"], b_n["pass_point"])
    for nm in NAMES[:2]:
        d_o, d_n = mo["d"][nm], mn["d"][nm]
        add("h3 (d)", f"{nm} ratio shift, 5% outliers", d_o["shift"], d_n["shift"],
            "within 3%", d_o["pass_point"], d_n["pass_point"])
    add("h3 (f)", "piece ray slope on truth displacement (all rows)",
        f"{mo['f_slope']:.4f} [{mo['f_ci'][0]:.4f}, {mo['f_ci'][1]:.4f}], far {mo['f_far']}",
        f"{mn['f_slope']:.4f} [{mn['f_ci'][0]:.4f}, {mn['f_ci'][1]:.4f}], far {mn['f_far']}",
        "0.98 to 1.02 (M1c f)", 0.98 <= mo["f_slope"] <= 1.02, 0.98 <= mn["f_slope"] <= 1.02)
    for nm in NAMES:
        add("h3 (g)", f"{nm}, truth displacement through the model", mo["g"][nm]["err"],
            mn["g"][nm]["err"], "within 5%", mo["g"][nm]["pass_"], mn["g"][nm]["pass_"])
    bo, bn = do["clause_b"], dn["clause_b"]
    add("h4", "D6 (b) median [95%] (frozen truth quad + c4)",
        f"{bo['median']:+.3f} [{bo['median_ci'][0]:+.3f}, {bo['median_ci'][1]:+.3f}]",
        f"{bn['median']:+.3f} [{bn['median_ci'][0]:+.3f}, {bn['median_ci'][1]:+.3f}]",
        "within 15%", abs(bo["median"]) <= 0.15, abs(bn["median"]) <= 0.15)
    add("h4", "D6 (b) area-weighted RMS [95%] (frozen truth)",
        f"{bo['rms']:.3f} [{bo['rms_ci'][0]:.3f}, {bo['rms_ci'][1]:.3f}]",
        f"{bn['rms']:.3f} [{bn['rms_ci'][0]:.3f}, {bn['rms_ci'][1]:.3f}]", "within 15%",
        bo["rms"] <= 0.15, bn["rms"] <= 0.15)
    for ro, rn in zip(swo, swn):
        op = f"{ro['truth_L']} + {ro['truth_E']}"
        add("h4 sweep", f"D6 (b) median / RMS, truth {op}",
            f"{ro['median']:+.3f} / {ro['rms']:.3f} (n {int(ro['rows_D_ok'])})",
            f"{rn['median']:+.3f} / {rn['rms']:.3f} (n {int(rn['rows_D_ok'])})",
            "both within 15%", ro["median"] <= 0.15 and ro["rms"] <= 0.15 and
            abs(ro["median"]) <= 0.15, abs(rn["median"]) <= 0.15 and rn["rms"] <= 0.15)
    return rows


def symm(x, step=0.05):
    b = math.ceil(max(abs(v) for v in x) / step - 1e-9) * step
    return [-b, b]


def main():
    o = t2_block(RES, "t2_aniso", RUNS / "d6/t2_truth.pkl", RES / "t2_aniso_run.json")
    n = t2_block(RUNS / "h1/t2_results", "t2_aniso", RUNS / "h1/d6/t2_truth.pkl",
                 RUNS / "h1/t2_results/t2_aniso_run.json")
    gs = gsim_rows(o, n)
    wcsv(RES / "h1_gsim.csv", gs)
    mo = m1c_block(json.loads((RES / "m1c_t2_summary.json").read_text()))
    mn = m1c_block(json.loads((RES / "h1_m1c_t2_summary.json").read_text()))
    do = json.loads((RES / "d6_t2_summary.json").read_text())
    dn = json.loads((RES / "h1_d6_t2_summary.json").read_text())
    swo = rcsv(RUNS / "h1/d6_sweep/sweep_old.csv")
    swn = rcsv(RUNS / "h1/d6_sweep/sweep_new.csv")
    wcsv(RES / "h1_d6_sweep.csv", swo + swn)
    gr = grade_rows(mo, mn, do, dn, swo, swn)
    wcsv(RES / "h1_grades.csv", gr)
    h2 = [r for r in gr if r["clause"] == "h2"]
    h2_pass = all(r["new_pass"] for r in h2)
    # bands from the two realizations together (used only if h2 fails): symmetric about
    # zero at the largest |point estimate| of either realization rounded up to 5%, with the
    # union of the two 95% intervals beside
    bands = {}
    for nm in NAMES:
        pts = [mo["b"][nm]["err"], mn["b"][nm]["err"]]
        bands[f"{nm} M gamma vs matched-row truth"] = dict(
            band=symm(pts), points=pts,
            ci_union=[min(mo["b"][nm]["lo"], mn["b"][nm]["lo"]),
                      max(mo["b"][nm]["hi"], mn["b"][nm]["hi"])])
    for nm in NAMES[:2]:
        pts = [mo["a"][nm]["ratio_err"], mn["a"][nm]["ratio_err"]]
        bands[f"{nm} ratio vs assigned"] = dict(
            band=symm(pts), points=pts,
            ci_union=[min(mo["a"][nm]["lo"], mn["a"][nm]["lo"]),
                      max(mo["a"][nm]["hi"], mn["a"][nm]["hi"])])
    summary = dict(
        h1=dict(gsim=gs, all_met=all(r["new_status"] == "met" for r in gs),
                old=o, new=n),
        h2=dict(rows=h2, passed=h2_pass,
                bands_from_both=bands if not h2_pass else None,
                matched_truth=dict(old=mo["matched_truth"], new=mn["matched_truth"]),
                readback=dict(old=mo["readback"], new=mn["readback"]),
                headline=dict(old=mo["m"], new=mn["m"]),
                ratios=dict(old=mo["ratio"], new=mn["ratio"]),
                matched_truth_ratios=dict(
                    old=[mo["matched_truth"][0] / mo["matched_truth"][2],
                         mo["matched_truth"][1] / mo["matched_truth"][2]],
                    new=[mn["matched_truth"][0] / mn["matched_truth"][2],
                         mn["matched_truth"][1] / mn["matched_truth"][2]])),
        h3=[r for r in gr if r["clause"].startswith("h3")],
        h4=dict(rows=[r for r in gr if r["clause"].startswith("h4")],
                old=dict(b=do["clause_b"], c=do["clause_c"]["ratios"],
                         n_grains=do["n_grains_D_ok"]),
                new=dict(b=dn["clause_b"], c=dn["clause_c"]["ratios"],
                         n_grains=dn["n_grains_D_ok"], interval_form=dn["interval_form"])),
        placements=dict(m1c_old=mo["placements"], m1c_new=mn["placements"],
                        d6_old=do["placements"], d6_new=dn["placements"]))
    (RES / "h1_summary.json").write_text(json.dumps(summary, indent=1, default=float) + "\n")
    for r in gs:
        print(r)
    for r in gr:
        print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()})
    print("h2 passed", h2_pass)
    for k, v in bands.items():
        print(k, v)


if __name__ == "__main__":
    main()
