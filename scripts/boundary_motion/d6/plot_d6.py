"""D6 figure: exact-bed calibration, per-grain effective M gamma on T2, class mobilities.

    uv run --group dev python scripts/boundary_motion/d6/plot_d6.py
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

RES = Path("docs/boundary_motion/results")


def read(name):
    with open(RES / name) as fh:
        return list(csv.DictReader(fh))


def main():
    cfg = json.loads(Path("scripts/boundary_motion/d6/frozen_config.json").read_text())
    beds = read("d6_beds.csv")
    grains = read("d6_t2_grains.csv")
    fits = read("d6_t2_fits.csv")
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.6))
    # panel 1: selected L and E on the validation beds
    a = ax[0]
    mk = {"sph": "o", "cap": "^", "bub": "s", "kel": "D", "t1gc": "v"}
    for q, col in (("L", "C0"), ("E", "C3")):
        cand = cfg[q]["candidate"]
        for r in beds:
            if r["quantity"] == q and r["candidate"] == cand and r["split"] == "valid":
                a.plot(float(r["bin_lo"]) * (1.03 if q == "E" else 1.0),
                       float(r["mean_ratio"]), mk[r["bed"]], color=col, ms=5, alpha=0.8)
    a.axhspan(0.97, 1.03, color="0.9", zorder=0)
    a.set_xscale("log")
    a.set_xlabel("R_eq / h (bin lower edge)")
    a.set_ylabel("scaled estimate / truth")
    a.set_title(f"(a) 2 pi L ({cfg['L']['candidate']}, blue), E ({cfg['E']['candidate']}, red)")
    # panel 2: per-grain k
    a = ax[1]
    ke = np.array([float(r["k_est"]) for r in grains])
    kt = np.array([float(r["k_true"]) for r in grains])
    ok = np.array([r["D_ok"] == "True" for r in grains])
    a.plot(kt[~ok], ke[~ok], ".", color="0.7", ms=3, label="D rule fails")
    a.plot(kt[ok], ke[ok], ".", color="C0", ms=4, label="clause (b) rows")
    x = np.linspace(0, 2.5, 10)
    a.plot(x, x, "k-", lw=0.8)
    a.fill_between(x, 0.85 * x, 1.15 * x, color="0.9", zorder=0)
    a.set_xlim(-0.5, 2.5)
    a.set_ylim(-0.5, 2.5)
    a.set_xlabel("truth MS fit, M gamma (um^2/min)")
    a.set_ylabel("estimate (um^2/min)")
    a.set_title("(b) per-grain effective M gamma on T2")
    a.legend(fontsize=8)
    # panel 3: class mobilities
    a = ax[2]
    arms = [r for r in fits if "interval" not in r["arm"]]
    w = 0.8 / len(arms)
    for i, r in enumerate(arms):
        v = [float(r["twin"]), float(r["low_angle"]), float(r["general"])]
        a.bar(np.arange(3) + (i - len(arms) / 2 + 0.5) * w, v, w, label=r["arm"])
    a.set_xticks(range(3), ["twin", "low angle", "general"])
    a.set_ylabel("M gamma (um^2/min)")
    a.set_title("(c) class mobilities")
    a.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(RES / "d6_t2.png", dpi=120)
    print("wrote", RES / "d6_t2.png")


if __name__ == "__main__":
    main()
