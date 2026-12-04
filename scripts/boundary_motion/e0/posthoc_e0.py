"""E0 post hoc diagnostic of the failed step-1 curvature map (simulation only; written after
step 1 failed, so everything here is post hoc and changes no grade).

1. Interval of the B prediction ratio per size bin (paired draws of A's map and B's own
   statistics, independent grain draws).
2. Split of the full-resolution k^ error into a scale part and a residual: per dataset and size
   bin, s = sum k^ k_t / sum k_t^2 (k^ against the truth curvature, simulation only), residual
   r = k^ - s k_t. The map and the B prediction are recomputed on the residual
   (Q_res = s^2(r / sqrt(nvar)), M_res = Q_res / Q_null). If the residual map transfers while
   the full one does not, the half difference predicts the noise part and the realization-
   dependent scale is what it cannot see.
3. Shared part of the half errors: corr(e_even, e_odd) per bin (A, B).
4. The map by face class (T3a face classes; simulation only) and the B prediction for the
   general class alone.

    uv run --group dev python -W ignore scripts/boundary_motion/e0/posthoc_e0.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import analyse_e0 as X  # noqa: E402


def main():
    s1 = json.loads((X.OUT / "step1.json").read_text())
    st = X.CFG["sim_states"]
    K = {ds: X.curv_rows(ds, st, True) for ds in ("A", "B")}
    dr = {"A": X.draws(np.r_[K["A"]["pair"].ravel()], seed=171),
          "B": X.draws(np.r_[K["B"]["pair"].ravel()], seed=172)}
    rows = []
    for b, lab in enumerate(X.SL):
        if lab == "<16":
            continue
        out = dict(bin=lab)
        A_, B_ = s1["curvature"]["A"][lab], s1["curvature"]["B"][lab]
        pr = np.sqrt(np.array(A_["_draws"]["M"]) * np.array(B_["_draws"]["Q_null"])
                     / np.array(B_["_draws"]["Q_full"]))
        out["pred_ratio"] = float(np.sqrt(A_["M"] * B_["Q_null"] / B_["Q_full"]))
        out["pred_ratio_ci"] = X.ci(pr)

        def stats(D, s, w=None):
            ww = np.ones(s.sum()) if w is None else w[s]
            xf, kt, nf = D["xf"][s], D["kt"][s], D["nf"][s]
            sc = np.sum(ww * xf * kt) / np.sum(ww * kt ** 2)
            r = (xf - sc * kt) / np.sqrt(nf)
            qr = X.e0.robust_var(r, None if w is None else ww)
            qd = X.e0.robust_var(D["zd"][s], None if w is None else ww)
            qf = X.e0.robust_var(D["zf"][s], None if w is None else ww)
            return sc, qr, qd, qf
        res = {}
        for ds in ("A", "B"):
            D = K[ds]
            s = D["size"] == b
            sc, qr, qd, qf = stats(D, s)
            bs = [stats(D, s, X.wts(D["pair"], d)) for d in dr[ds]]
            res[ds] = (sc, qr, qd, qf, np.array(bs))
            out[f"scale_{ds}"] = sc
            out[f"scale_{ds}_ci"] = X.ci([v[0] for v in bs])
            out[f"Q_res_{ds}"] = qr
            out[f"M_res_{ds}"] = qr / qd
            out[f"M_res_{ds}_ci"] = X.ci([v[1] / v[2] for v in bs])
            out[f"corr_half_err_{ds}"] = float(np.corrcoef(D["xe"][s] - D["kt"][s],
                                                           D["xo"][s] - D["kt"][s])[0, 1])
            out[f"n_{ds}"] = int(s.sum())
        a, bb = res["A"], res["B"]
        out["pred_ratio_res"] = float(np.sqrt((a[1] / a[2]) * bb[2] / bb[1]))
        out["pred_ratio_res_ci"] = X.ci(np.sqrt((a[4][:, 1] / a[4][:, 2]) * bb[4][:, 2]
                                                / bb[4][:, 1]))
        rows.append(out)
        print(json.dumps(out, default=float))
    X.write_csv(X.RES / "e0_posthoc_step1.csv", rows)
    crow = []
    for ds in ("A", "B"):
        D = K[ds]
        cls = {}
        for k in st:
            sta, _ = X.truth_state(ds, k)
            for p, c in zip(sta.faces.pair, sta.faces.cls):
                cls[(k, int(p[0]), int(p[1]))] = int(c)
        c = np.array([cls.get((int(k), int(i), int(j)), -1)
                      for k, i, j in zip(D["k"], D["i"], D["j"])])
        for b, lab in enumerate(X.SL):
            nb = int((D["size"] == b).sum())
            for cc, nm in enumerate(("twin", "low_angle", "general")):
                s = (D["size"] == b) & (c == cc)
                if s.sum() < 30:
                    continue
                qf, qd = X.rvar(D, "zf", s), X.rvar(D, "zd", s)
                crow.append(dict(dataset=ds, bin=lab, cls=nm, n=int(s.sum()),
                                 frac_of_bin=float(s.sum() / max(nb, 1)), Q_full=qf,
                                 Q_null=qd, M=qf / qd))
    for r in crow:
        if r["dataset"] == "B" and r["cls"] == "general":
            a = [q for q in crow if q["dataset"] == "A" and q["cls"] == "general"
                 and q["bin"] == r["bin"]][0]
            r["pred_ratio_general_from_A"] = float(np.sqrt(a["M"] * r["Q_null"] / r["Q_full"]))
    X.write_csv(X.RES / "e0_posthoc_class.csv", crow)
    print(json.dumps(crow, default=float))
    (X.OUT / "posthoc_step1.json").write_text(json.dumps(dict(bins=rows, classes=crow),
                                                         indent=1, default=float) + "\n")


if __name__ == "__main__":
    main()
