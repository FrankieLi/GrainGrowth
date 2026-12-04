"""X1 (post hoc diagnostic): locate the absolute-scale bias of the M1c headline.

Reads only existing outputs: the frozen M1c analyses (`analysis.pkl`) of T2 (runs/m1c), H1
(runs/h1/m1c) and T3b (runs/t3b/<tag>/m1c_<window>), and the groundtruth face tables of the
states they used (face arrays of the state npz; fine labels only for T3a wall adjacency). No
simulation, no measurement, no grader or config edit, no rescoring.

Per dataset and class the headline/read-back ratio is telescoped exactly (logs add):

    m_H / m_TF = (m_RR / m_TF) (m_M / m_RR) (m_Hx / m_M) (m_H / m_Hx)
                 row selection  truth defn   displacement curvature model

- m_TF: read-back truth-fit of the window's states (T3b: the graded truth-fit of
  t3b_grades.csv; T2, H1: M1c's read-back fit, m_rb in analysis.pkl);
- m_RR: the read-back definition (state velocity on state curvature, both ends pooled) on the
  estimator's own rows and weights;
- m_M: matched-row truth (interval displacement / dt on the mean truth curvature of the two
  states; m_ref);
- m_Hx: headline displacement arm (mesh piece ray) on truth curvature (OLS; the M1c diagnostic);
- m_H: the headline (`rc_hom_broad`).
The truth-definition term is split at m_VM, the interval mean of the two end velocities on the
mean curvature: m_VM / m_RR (curvature averaging and end pooling) and m_M / m_VM (time
average of velocity against the mean of its end values, the trapezoid term).

Intervals: grain bootstrap with the M1c seeds ([77, b], grains of the rows), so the stored
headline and diagnostic draws are paired with recomputed truth draws (100 draws, the stored
side draws). Row-selection draws resample grains of rows and truth faces together.
Placement spread: every ratio per placement (headline refitted per placement).

    uv run --group dev python -W ignore scripts/boundary_motion/x1/diagnose_x1.py
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import pickle
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(HERE))
import x1lib as X  # noqa: E402

NAMES = ("twin", "low_angle", "general")
HEAD = "headline: rc_hom_broad, mesh piece ray M1c, area weights"
DIAG = "headline arm vs truth curvature (OLS, diagnostic)"
NB = 100


def datasets(root: Path) -> list[dict]:
    out = [dict(name="T2", pkl=root / "runs/m1c/analysis.pkl",
                states=[root / f"runs/t2/aniso/t2_aniso_s{k}" for k in range(5)],
                cfg=root / "scripts/boundary_motion/m1c/frozen_config.json", h_fine=None,
                tf=None, wall=False),
           dict(name="H1", pkl=root / "runs/h1/m1c/analysis.pkl",
                states=[root / f"runs/h1/t2_aniso/t2_aniso_s{k}" for k in range(5)],
                cfg=root / "scripts/boundary_motion/m1c/frozen_config.json", tf=None,
                wall=False)]
    grades = list(csv.DictReader(open(root / "docs/boundary_motion/results/t3b_grades.csv")))
    for tag in "ABC":
        for w, ks in (("main", [1, 2, 3, 4, 5]), ("start", [0, 1])):
            tf = [float(next(r["truth_fit"] for r in grades if r["tag"] == tag
                             and r["window"] == w and r["quantity"] == f"abs {nm}"))
                  for nm in NAMES]
            out.append(dict(name=f"{tag}-{w}", pkl=root / f"runs/t3b/{tag}/m1c_{w}/analysis.pkl",
                            states=[root / f"runs/t3a/{tag}/states/t3a_{tag}_s{k}" for k in ks],
                            cfg=root / f"runs/t3b/{tag}/m1c_{w}/m1c_config.json", tf=tf,
                            wall=True, reclass=(tag == "C")))
    return out


def task(ds: dict) -> dict:
    t0 = time.time()
    os.environ["OMP_NUM_THREADS"] = "1"
    a = pickle.loads(Path(ds["pkl"]).read_bytes())
    A = a["A"]
    cfg = json.loads(Path(ds["cfg"]).read_text())
    model = json.loads((ROOT / "scripts/boundary_motion/t2/t2_property_model.json").read_text())
    S = [X.load_faces(p, model if ds.get("reclass") else None, labels=ds["wall"])
         for p in ds["states"]]
    res = dict(name=ds["name"], rows=int(len(A["k"])), placements=np.unique(A["placement"]).tolist())
    mH, BH = a["fits"][HEAD]
    mHx, BHx = a["fits"][DIAG]
    TF4 = X.readback(S, min_area=4.0)
    TF64 = X.readback(S, min_area=64.0)
    mTF = np.asarray(ds["tf"]) if ds["tf"] is not None else np.asarray(a["m_rb"])
    res["m_tf_source"] = "t3b_grades.csv truth_fit" if ds["tf"] is not None else "m_rb (M1c)"
    res["m_tf"] = mTF.tolist()
    res["m_tf_recomputed_a4"] = X.slope_cls(TF4["y"], TF4["x"], TF4["w"], TF4["cls"]).tolist()
    res["m_tf_recomputed_a64"] = X.slope_cls(TF64["y"], TF64["x"], TF64["w"],
                                             TF64["cls"]).tolist()
    res["tf_faces_a64"] = [int((TF64["cls"] == c).sum()) for c in range(3)]
    w = A["w0"]
    m = X.ladder(A, w)
    m["H"], m["Hx"], m["TF"] = np.asarray(mH), np.asarray(mHx), mTF
    res["ladder"] = {k: np.asarray(v).tolist() for k, v in m.items()}
    res["m_ref_check"] = float(np.nanmax(np.abs(m["M"] / a["m_ref"] - 1)))
    res["terms"] = X.terms(m)

    # paired grain bootstrap of the ladder
    grains = np.unique(A["pair"])
    draws = []
    for b in range(NB):
        gw = X.grain_weights(A["pair"], np.random.default_rng([77, b]), grains)
        mb = X.ladder(A, w * gw)
        mb["H"], mb["Hx"] = BH[b], BHx[b]
        draws.append(mb)
    # row selection: rows and truth faces resampled by the same grains
    gall = np.union1d(grains, np.unique(TF64["pair"] if ds["tf"] is not None else TF4["pair"]))
    TFb = TF64 if ds["tf"] is not None else TF4
    for b, mb in enumerate(draws):
        rng = np.random.default_rng([78, b])
        cnt = np.bincount(rng.integers(0, len(gall), len(gall)), minlength=len(gall))
        def gwt(p):
            pos = np.searchsorted(gall, p)
            return 0.5 * (cnt[pos[:, 0]] + cnt[pos[:, 1]])
        mb_rr = X.ladder(A, w * gwt(A["pair"]))["RR"]
        mb_tf = X.slope_cls(TFb["y"], TFb["x"], TFb["w"] * gwt(TFb["pair"]), TFb["cls"])
        mb["row_rr"], mb["row_tf"] = mb_rr, mb_tf
    res["terms_ci"] = X.terms_ci(draws)

    # per placement (headline refitted per placement)
    pl = {}
    for p in np.unique(A["placement"]):
        s = A["placement"] == p
        Ap = X.sub(A, s)
        mp = X.ladder(Ap, Ap["w0"])
        mp["H"] = X.headline(Ap, cfg, Ap["w0"]).m
        mp["Hx"] = X.slope_cls(Ap["y_piece"], Ap["x_true"], Ap["w0"], Ap["cls"])
        mp["TF"] = mTF
        pl[int(p)] = dict(ladder={k: np.asarray(v).tolist() for k, v in mp.items()},
                          terms=X.terms(mp))
    res["per_placement"] = pl

    # truth definition detail
    res["truth"] = X.truth_detail(A, w, S, cfg)
    # curvature model localization
    r = X.headline(A, cfg, w)
    res["headline_refit_check"] = float(np.nanmax(np.abs(r.m / np.asarray(mH) - 1)))
    res["curv"] = X.curvature_localize(A, w, r, S, cfg["h_um"], wall=ds["wall"])
    res["wall_s"] = time.time() - t0
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=ROOT)
    ap.add_argument("--out", type=Path, default=ROOT / "runs/x1")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--only", nargs="*")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    ds = datasets(args.root)
    if args.only:
        ds = [d for d in ds if d["name"] in args.only]
    with Pool(args.workers, maxtasksperchild=1) as pool:
        out = pool.map(task, ds, chunksize=1)
    for r in out:
        (args.out / f"x1_{r['name']}.json").write_text(json.dumps(r, indent=1, default=float))
        print(r["name"], f"{r['wall_s']:.0f} s", flush=True)


if __name__ == "__main__":
    main()
