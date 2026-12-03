"""M1c figure: design candidates fed truth displacement, class M gamma per arm against the
matched-row truth on the scored placements, class ratios per interval.

    uv run --group dev python scripts/boundary_motion/m1c/plot_m1c.py
"""
from __future__ import annotations

import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

REPO = Path(__file__).resolve().parents[3]
RES = REPO / "docs/boundary_motion/results"
NAMES = ("twin", "low_angle", "general")
COL = {"twin": "#1f77b4", "low_angle": "#ff7f0e", "general": "#2ca02c",
       "all (one class)": "#7f7f7f"}


def f(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return np.nan


def main():
    des = list(csv.DictReader(open(RES / "m1c_design_fits.csv")))
    fits = list(csv.DictReader(open(RES / "m1c_t2_fits.csv")))
    ints = list(csv.DictReader(open(RES / "m1c_t2_intervals.csv")))
    fig, ax = plt.subplots(1, 3, figsize=(16, 4.8))
    a = ax[0]
    cands = list(dict.fromkeys(r["candidate"] for r in des))
    for q, cnd in enumerate(cands):
        for r in des:
            if r["candidate"] != cnd or r["bed"] not in ("t2 M1b rows", "t1v law surrogate"):
                continue
            off = {"twin": -0.24, "low_angle": -0.08, "general": 0.08,
                   "all (one class)": 0.24}[r["cls"]]
            a.plot(f(r["err"]), q + off, "o" if r["bed"].startswith("t2") else "s",
                   color=COL[r["cls"]], ms=4)
    a.axvspan(-0.05, 0.05, color="0.9")
    a.set_yticks(range(len(cands)))
    a.set_yticklabels(cands, fontsize=7)
    a.set_xlim(-0.7, 0.4)
    a.set_xlabel("M gamma / matched-row truth - 1 (truth displacement)")
    a.set_title("design: circles T2 M1b rows by class, squares T1v surrogate\n(band: clause g)",
                fontsize=9)
    a = ax[1]
    arms = [r["arm"] for r in fits if r["cls"] == "general" and r["group"] in
            ("headline", "variant")]
    for q, arm in enumerate(arms):
        for c, nm in enumerate(NAMES):
            r = [x for x in fits if x["arm"] == arm and x["cls"] == nm][0]
            v, lo, hi = (f(r["m_vs_matched_truth"]), f(r.get("m_vs_matched_truth_lo")),
                         f(r.get("m_vs_matched_truth_hi")))
            a.errorbar(v, q + (c - 1) * 0.22, xerr=[[v - lo], [hi - v]] if np.isfinite(lo)
                       else None, fmt="o", color=COL[nm], ms=4, label=nm if q == 0 else None)
    a.axvspan(-0.15, 0.15, color="0.9")
    a.set_yticks(range(len(arms)))
    a.set_yticklabels([x[:46] for x in arms], fontsize=6)
    a.set_xlim(-0.8, 0.5)
    a.set_xlabel("M gamma / matched-row truth - 1")
    a.legend(fontsize=8)
    a.set_title("T2 placements scored: class M gamma per arm (band: clause b)", fontsize=9)
    a = ax[2]
    labs = []
    for q, iv in enumerate(sorted({r["arm"] for r in ints}, key=lambda s: (s == "pooled", s))):
        labs.append(iv)
        for c, nm in enumerate(NAMES[:2]):
            r = [x for x in ints if x["arm"] == iv and x["cls"] == nm][0]
            v, lo, hi = f(r["ratio"]), f(r["ratio_lo"]), f(r["ratio_hi"])
            a.errorbar(q + (c - 0.5) * 0.2, v, yerr=[[v - lo], [hi - v]], fmt="o",
                       color=COL[nm], ms=4, label=nm if q == 0 else None)
    for ra, nm in ((0.45, "twin"), (0.6, "low_angle")):
        a.axhspan(ra * 0.9, ra * 1.1, color=COL[nm], alpha=0.15)
        a.axhline(ra, color=COL[nm], ls="--", lw=0.8)
    a.set_xticks(range(len(labs)))
    a.set_xticklabels(labs, fontsize=8)
    a.set_ylabel("M gamma ratio to general")
    a.set_title("T2: class ratios per interval and pooled (bands: clause a)", fontsize=9)
    a.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(RES / "m1c_t2.png", dpi=110)
    print("wrote", RES / "m1c_t2.png")


if __name__ == "__main__":
    main()
