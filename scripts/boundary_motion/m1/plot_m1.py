"""M1 figure: docs/boundary_motion/results/m1_t2.png from runs/m1/analysis.pkl and the CSVs.

    uv run --group dev python scripts/boundary_motion/m1/plot_m1.py
"""
from __future__ import annotations

import csv
import pickle
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

REPO = Path(__file__).resolve().parents[3]
RES = REPO / "docs/boundary_motion/results"
COL = ("#2a78d6", "#eb6834", "#1baf7a")       # twin, low angle, general (fixed order)
NAMES = ("twin", "low angle", "general")
INK, MUTED = "#333333", "#888888"


def rows(name):
    with open(RES / name) as fh:
        return list(csv.DictReader(fh))


def main():
    with open(REPO / "runs/m1/analysis.pkl", "rb") as fh:
        D = pickle.load(fh)
    A, model, m_ref = D["A"], D["model"], D["m_ref"]
    fig, ax = plt.subplots(1, 3, figsize=(16, 4.8))
    # (1) scatter with fitted lines
    a = ax[0]
    m_head = D["fits"]["mesh ray, mixture + EIV factor (headline)"][0]
    m_ols = D["fits"]["mesh ray, plain regression (OLS)"][0]
    xs = np.linspace(-0.05, 0.03, 10)
    for c in range(3):
        s = (A["cls"] == c) & (A["placement"] == 3)
        a.plot(A["x1"][s], A["y_mesh"][s], "o", ms=3.5, color=COL[c], alpha=0.5,
               mec="white", mew=0.4, label=f"{NAMES[c]} ({s.sum()} faces)")
        a.plot(xs, m_head[c] * xs, "-", color=COL[c], lw=2)
        a.plot(xs, m_ols[c] * xs, ":", color=COL[c], lw=1.5)
    a.set_xlabel("D3 off r 2 h curvature, mean of two states (1/um)")
    a.set_ylabel("mesh ray displacement / dt (um/min)")
    a.set_title("in-regime face intervals, placement 3\nsolid: mixture + EIV; dotted: plain "
                "regression", fontsize=10)
    a.set_xlim(-0.05, 0.03)
    a.set_ylim(-0.05, 0.04)
    a.legend(fontsize=8, frameon=False, loc="upper left")
    # (2) class M gamma by arm, relative to the T2 truth fit
    a = ax[1]
    arms = ["truth v vs truth kappa, states 0-4 (T2 read-back)",
            "mesh ray, mixture + EIV factor (headline)", "D1 l1local, mixture + EIV factor",
            "mesh ray, EIV factor, no background", "mesh ray, mixture + EIV tau S1",
            "mesh ray, plain regression (OLS)",
            "truth disp vs truth kappa, estimator rows and pairing"]
    short = ["T2 truth fit", "headline (mesh)", "D1", "no background", "tau S1",
             "plain OLS", "truth, est. rows"]
    R = rows("m1_t2_fits.csv")
    for q, arm in enumerate(arms):
        for c, cl in enumerate(("twin", "low_angle", "general")):
            r = [x for x in R if x["arm"] == arm and x["cls"] == cl][0]
            m, lo, hi = float(r["m_um2_per_min"]), float(r["m_lo"]), float(r["m_hi"])
            y = q + (c - 1) * 0.22
            a.errorbar(m / m_ref[c], y, xerr=[[(m - lo) / m_ref[c]], [(hi - m) / m_ref[c]]],
                       fmt="o", color=COL[c], ms=6, lw=1.5, mec="white",
                       label=NAMES[c] if q == 0 else None)
    a.axvline(1, color=MUTED, lw=1)
    for c in range(3):
        a.axvline(model[c] / m_ref[c], color=COL[c], lw=1, ls="--")
    a.axvspan(0.85, 1.15, color="#eeeeee", zorder=0)
    a.set_yticks(range(len(arms)))
    a.set_yticklabels(short, fontsize=9)
    a.invert_yaxis()
    a.set_xlabel("M gamma / T2 truth fit (band: clause b, 15%; dashed: assigned)")
    a.set_title("class M gamma, 95% grain bootstrap", fontsize=10)
    a.legend(fontsize=8, frameon=False, loc="lower right")
    # (3) ratio to general per interval and pooled
    a = ax[2]
    RI = rows("m1_t2_intervals.csv")
    labels = ["interval 1", "interval 2", "interval 3", "interval 4", "pooled"]
    for c, cl in enumerate(("twin", "low_angle")):
        for q, lab in enumerate(labels):
            r = [x for x in RI if x["arm"] == lab and x["cls"] == cl][0]
            v, lo, hi = float(r["ratio"]), float(r["ratio_lo"]), float(r["ratio_hi"])
            a.errorbar(q + (c - 0.5) * 0.25, v, yerr=[[v - lo], [hi - v]], fmt="o",
                       color=COL[c], ms=6, mec="white", label=NAMES[c] if q == 0 else None)
        ra = model[c] / model[2]
        a.axhspan(ra * 0.9, ra * 1.1, color=COL[c], alpha=0.12, lw=0)
        a.axhline(ra, color=COL[c], lw=1, ls="--")
    a.set_xticks(range(len(labels)))
    a.set_xticklabels(labels, fontsize=9)
    a.set_ylabel("M gamma(class) / M gamma(general)")
    a.set_title("class ratios (band: clause a, 10% of assigned)", fontsize=10)
    a.legend(fontsize=8, frameon=False)
    for a in ax:
        a.spines[["top", "right"]].set_visible(False)
        a.tick_params(colors=INK, labelsize=8)
    fig.tight_layout()
    fig.savefig(RES / "m1_t2.png", dpi=80)


if __name__ == "__main__":
    main()
