"""M1b figure: exact-bed calibration of the rim identity, class M gamma per arm against the
matched-row truth, class ratios per interval.

    uv run --group dev python scripts/boundary_motion/m1b/plot_m1b.py
"""
from __future__ import annotations

import csv
import pickle
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from calib_tables import arrays, face_table  # noqa: E402

REPO = HERE.parents[2]
RES = REPO / "docs/boundary_motion/results"
NAMES = ("twin", "low_angle", "general")
COL = dict(twin="#1f77b4", low_angle="#ff7f0e", general="#2ca02c")


def main():
    cal = pickle.load(open("runs/m1b/calib.pkl", "rb"))
    F = arrays(face_table(cal))
    fits = list(csv.DictReader(open(RES / "m1b_t2_fits.csv")))
    ints = list(csv.DictReader(open(RES / "m1b_t2_intervals.csv")))
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.6))
    a = ax[0]
    for bed, mk in (("bubble", "o"), ("cap", "x"), ("t1v", ".")):
        s = (F["bed"] == bed) & np.isfinite(F["rim_raw"]) & (F["rimq_raw"] >= 0.15)
        a.scatter(F["t_kap"][s], F["rim_raw"][s], s=12, marker=mk, alpha=0.6,
                  label=f"{bed} ({s.sum()})")
    lim = 0.3
    a.plot([-lim, lim], [-lim, lim], "k--", lw=0.8)
    a.set_xlim(-lim, 0.05); a.set_ylim(-lim, 0.08)
    a.set_xlabel("true face-mean curvature (1/um)")
    a.set_ylabel("rim identity, mesher vertices (1/um)")
    a.set_title("exact beds: rim identity vs truth (q >= 0.15)")
    a.legend(fontsize=8)
    a = ax[1]
    arms = [r["arm"] for r in fits if r["cls"] == "general" and r["group"] in
            ("headline", "variant")]
    for q, arm in enumerate(arms):
        for c, nm in enumerate(NAMES):
            r = [x for x in fits if x["arm"] == arm and x["cls"] == nm][0]
            v = float(r["m_vs_matched_truth"])
            lo = float(r.get("m_vs_matched_truth_lo") or np.nan)
            hi = float(r.get("m_vs_matched_truth_hi") or np.nan)
            a.errorbar(v, q + (c - 1) * 0.22, xerr=[[v - lo], [hi - v]] if np.isfinite(lo)
                       else None, fmt="o", color=COL[nm], ms=4,
                       label=nm if q == 0 else None)
    a.axvspan(-0.15, 0.15, color="0.9")
    a.set_yticks(range(len(arms)))
    a.set_yticklabels([x[:44] for x in arms], fontsize=6)
    a.set_xlabel("M gamma / matched-row truth - 1")
    a.set_xlim(-0.8, 0.8)
    a.legend(fontsize=8)
    a.set_title("T2: class M gamma per arm (band: clause b)")
    a = ax[2]
    labs = []
    for q, iv in enumerate(sorted({r["arm"] for r in ints}, key=lambda s: (s == "pooled", s))):
        labs.append(iv)
        for c, nm in enumerate(NAMES[:2]):
            r = [x for x in ints if x["arm"] == iv and x["cls"] == nm][0]
            v, lo, hi = float(r["ratio"]), float(r["ratio_lo"]), float(r["ratio_hi"])
            a.errorbar(q + (c - 0.5) * 0.2, v, yerr=[[v - lo], [hi - v]], fmt="o",
                       color=COL[nm], ms=4, label=nm if q == 0 else None)
    for ra, nm in ((0.45, "twin"), (0.6, "low_angle")):
        a.axhspan(ra * 0.9, ra * 1.1, color=COL[nm], alpha=0.15)
        a.axhline(ra, color=COL[nm], ls="--", lw=0.8)
    a.set_xticks(range(len(labs)))
    a.set_xticklabels(labs, fontsize=8)
    a.set_ylabel("M gamma ratio to general")
    a.set_title("T2: class ratios per interval and pooled (bands: clause a)")
    a.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(RES / "m1b_t2.png", dpi=110)
    print("wrote", RES / "m1b_t2.png")


if __name__ == "__main__":
    main()
