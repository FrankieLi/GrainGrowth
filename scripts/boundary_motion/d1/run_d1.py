"""D1 error study: swept volume per face with six area arms (python/ggm/motion/direct_d1.py),
scored by the I0 evaluator on the T0 flows and the T1 geometries at h = 4 and 2 um.

Beds (regenerate first, into this worktree's runs/):

    uv run --group dev python -W ignore scripts/boundary_motion/t0/run_bed.py --out runs/t0 \
        --results runs/t0/results
    uv run --group dev python -W ignore scripts/boundary_motion/t1/run_t1.py --out runs/t1 \
        --results runs/t1/results
    uv run --group dev python -W ignore scripts/boundary_motion/d1/run_d1.py --out runs/d1

Clean study: every flow and geometry, random sub-voxel placements (rigid shifts of the grid,
seeds), every state pair at lag 1 to 4 (T0) or 1 to 2 (T1), so v dt / h spans 0.05 to 8.
Extra bed `plane_slow`: the T0 inclined plane translating 1 um per interval (built here), the
sub-voxel counterpart of `plane_translate`. Corruption study at h = 4 um, lag 1: boundary label
noise and missing boundary voxels from the virtual experiment, independent per state.

Writes runs/d1/faces.csv.gz (every face, not committed) and in --results: d1_summary.csv (one
row per bed, h, lag, arm: evaluator bias, RMS, 95% intervals), d1_regimes.csv (area-weighted
error pooled by |d|/h bin and bed class), d1_corrupt.csv, d1_gbias.csv, d1_gate.json and
d1_study.png. No wall-clock times in the committed files.
"""
from __future__ import annotations

import argparse
import csv
import gzip
import json
import os
import time
from dataclasses import replace
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from ggm.motion import t0
from ggm.motion.direct_d1 import ARMS, d1_direct, volume_areas
from ggm.motion.evaluate import evaluate
from ggm.motion.groundtruth import load_state
from ggm.motion.vexp import VirtualExperiment

UM = 1e-3
REPO = Path(__file__).resolve().parents[3]
T0_FLOWS = ("sphere_shrink", "cylinder_shrink", "plane_translate", "plane_static")
T1_GEOMS = ("sphere", "cylinder", "tricrystal", "four_grains", "voronoi")
CLASS = {"sphere_shrink": "isotropic", "t1_sphere": "isotropic",
         "cylinder_shrink": "confined", "t1_cylinder": "confined", "t1_tricrystal": "confined",
         "plane_translate": "plane", "plane_slow": "plane", "plane_static": "plane",
         "t1_four_grains": "network", "t1_voronoi": "network"}
BINS = (0.0, 0.25, 0.5, 1.0, 2.0, 4.0, 1e9)
CORRUPT = (("noise", 0.05), ("noise", 0.2), ("missing", 0.05), ("missing", 0.2))


# ---------------------------------------------------------------------- beds
def load_beds(t0_dir: Path, t1_dir: Path) -> dict:
    beds = {}
    man = json.loads((t0_dir / "bed.json").read_text())
    for name in T0_FLOWS:
        beds[name] = [load_state(p) for p in man[name]["states"]]
    n = np.asarray(t0.PLANE_NORMAL) / np.linalg.norm(t0.PLANE_NORMAL)
    flow = t0.PlaneFlow(tuple(t0.CENTRE - 2 * UM * n), t0.PLANE_NORMAL, 1 * UM)
    beds["plane_slow"] = t0.flow_states(flow, 5, edge=4 * UM)     # mesh unused by D1
    for g in T1_GEOMS:
        files = sorted((t1_dir / g).glob(f"{g}_s*.json"),
                       key=lambda p: int(p.stem.rsplit("s", 1)[1]))
        beds[f"t1_{g}"] = [load_state(p.with_suffix("")) for p in files]
    return beds


def lag_truth(states, k0, k1):
    """State k1 with faces.displacement summed over states k0+1 .. k1 (time integral of the
    face-mean velocity, the groundtruth definition)."""
    tgt = states[k1]
    idx = tgt.faces.index()
    tot = np.zeros(len(tgt.faces.pair))
    for k in range(k0 + 1, k1 + 1):
        f = states[k].faces
        for r, (a, b) in enumerate(f.pair.tolist()):
            if (a, b) in idx:
                tot[idx[(a, b)]] += f.displacement[r]
    return replace(tgt, faces=replace(tgt.faces, displacement=tot))


def domain(states):
    d = states[0].domain or t0.DOMAIN
    return d["lo"], d["hi"]


# ---------------------------------------------------------------------- one task
def task(args):
    """One bed at one spacing with one corruption setting: all seeds and lags."""
    bed, states, h_um, n_seed, lags, corr, n_boot = args
    h = h_um * UM
    lo, hi = domain(states)
    rng = np.random.default_rng(1000 + int(h_um * 10) + 97 * sorted(CLASS).index(bed))
    kw = {}
    if corr:
        kw = (dict(label_noise=corr[1]) if corr[0] == "noise"
              else dict(missing_fraction=corr[1], missing_band_only=True))
    ctag = f"{corr[0]} {corr[1]:g}" if corr else "none"
    runs = {(arm, lag): [] for arm in ARMS for lag in lags}
    seed_of = {(arm, lag): [] for arm in ARMS for lag in lags}
    faces, gx_rows = [], []
    for s in range(n_seed):
        shift = tuple(rng.uniform(0, h, 3))
        meas, areas = [], []
        for k, st in enumerate(states):
            ve = VirtualExperiment.covering(lo, hi, h, sampling="centre", rigid_shift=shift,
                                            seed=10_000 * s + k, **kw)
            meas.append(ve.run(st))
        base = int(max(m.labels.max() for m in meas)) + 1
        areas = [volume_areas(m, ARMS, base=base) for m in meas]
        for lag in lags:
            for k0 in range(len(states) - lag):
                k1 = k0 + lag
                truth = lag_truth(states, k0, k1)
                outs = d1_direct(meas[k0], meas[k1], areas_a=areas[k0], areas_b=areas[k1])
                tidx = truth.faces.index()
                for arm, o in outs.items():
                    o.wall_s = None
                    runs[(arm, lag)].append((truth, o))
                    seed_of[(arm, lag)].append(s)
                    for q, (a, b) in enumerate(o.face_pair.tolist()):
                        if (a, b) not in tidx:
                            continue
                        r = tidx[(a, b)]
                        dt_ = truth.faces.displacement[r]
                        faces.append((bed, ctag, h_um, arm, lag, s, k1, a, b,
                                      truth.faces.area[r] / UM ** 2, dt_ / UM,
                                      o.face_displacement[q] / UM))
                        if arm == ARMS[0]:
                            gx = (o.meta["gross_volume"][q] - abs(o.meta["net_volume"][q]))
                            gx_rows.append(gx / truth.faces.area[r] / UM)
    summ = []
    for (arm, lag), rr in runs.items():
        if not rr:
            continue
        res, _ = evaluate(rr, voxel_um=h_um, n_boot=n_boot, seed=lag)
        fd = res["face_displacement"]
        dtr = np.concatenate([t.faces.displacement for t, _ in rr]) / UM
        ws = np.concatenate([t.faces.area for t, _ in rr])
        # G-bias inputs: area-weighted mean signed error per seed
        e_seed = {}
        for (t, o), s in zip(rr, seed_of[(arm, lag)]):
            ke = {tuple(p): q for q, p in enumerate(o.face_pair.tolist())}
            for r, (a, b) in enumerate(t.faces.pair.tolist()):
                if (a, b) in ke and np.isfinite(o.face_displacement[ke[(a, b)]]):
                    e_seed.setdefault(s, []).append(
                        ((o.face_displacement[ke[(a, b)]] - t.faces.displacement[r]) / UM,
                         t.faces.area[r]))
        sm = np.array([np.average([e for e, _ in v], weights=[w for _, w in v])
                       for v in e_seed.values()])
        summ.append(dict(
            bed=bed, cls=CLASS[bed], h_um=h_um, corruption=ctag,
            lag=lag, arm=arm, n_seeds=n_seed, n_runs=res["n_runs"],
            n_faces=res["n_faces_matched"], n_missing=res["n_faces_missing"],
            n_extra=res["n_faces_extra"],
            abs_d_over_h_mean=float(np.average(np.abs(dtr), weights=ws) / h_um),
            bias_um=fd["bias_um"], bias_lo=fd["ci95"]["bias_um"][0],
            bias_hi=fd["ci95"]["bias_um"][1], rms_um=fd["rms_um"],
            rms_lo=fd["ci95"]["rms_um"][0], rms_hi=fd["ci95"]["rms_um"][1],
            rel_bias=fd["rel_bias"], rel_rms=fd["rel_rms"],
            seed_mean_err_um=float(sm.mean()),
            seed_se_um=float(sm.std(ddof=1) / np.sqrt(len(sm))) if len(sm) > 1 else np.nan,
            noise_floor_um=res["noise_floor_um"],
            gross_excess_um=float(np.mean(gx_rows)) if gx_rows else np.nan))
    return summ, faces


# ---------------------------------------------------------------------- pooling
def regimes(faces, n_boot=1000, seed=0):
    """Area-weighted RMS and bias by (h, class, |d|/h bin, arm); 95% intervals from a bootstrap
    over seeds, then faces (as the evaluator does over runs, then faces)."""
    rng = np.random.default_rng(seed)
    F = faces
    out = []
    cls = np.array([CLASS[b] for b in F["bed"]])
    dh = np.abs(F["d_true_um"]) / F["h_um"]
    b = np.digitize(dh, BINS) - 1
    for h in sorted(set(F["h_um"].tolist())):
        for c in ["all"] + sorted(set(cls.tolist())):
            for bi in range(len(BINS) - 1):
                for arm in ARMS:
                    m = ((F["h_um"] == h) & (F["arm"] == arm) & (b == bi)
                         & np.isfinite(F["d_est_um"]) & (F["lag"] > 0))
                    if c != "all":
                        m &= cls == c
                    if m.sum() < 5:
                        continue
                    e = F["d_est_um"][m] - F["d_true_um"][m]
                    w = F["area_um2"][m]
                    g = np.array([f"{x}/{y}" for x, y in zip(F["bed"][m], F["seed"][m])])
                    ug = np.unique(g)
                    gi = [np.flatnonzero(g == u) for u in ug]
                    vals = []
                    for _ in range(n_boot):
                        pick = rng.integers(0, len(gi), len(gi))
                        idx = np.concatenate([gi[p][rng.integers(0, len(gi[p]), len(gi[p]))]
                                              for p in pick])
                        ww = w[idx] / w[idx].sum()
                        vals.append([np.sqrt((ww * e[idx] ** 2).sum()), (ww * e[idx]).sum()])
                    lo_, hi_ = np.percentile(vals, [2.5, 97.5], axis=0)
                    ww = w / w.sum()
                    out.append(dict(h_um=h, cls=c, bin_lo=BINS[bi],
                                    bin_hi=BINS[bi + 1] if BINS[bi + 1] < 1e8 else "inf",
                                    arm=arm, n=int(m.sum()),
                                    rms_um=float(np.sqrt((ww * e ** 2).sum())),
                                    rms_lo=lo_[0], rms_hi=hi_[0],
                                    bias_um=float((ww * e).sum()), bias_lo=lo_[1],
                                    bias_hi=hi_[1]))
    return out


def best_arms(reg):
    """Lowest RMS per (h, class, bin); ties (overlapping intervals with the best) listed."""
    rows = []
    keys = sorted({(r["h_um"], r["cls"], r["bin_lo"]) for r in reg})
    for k in keys:
        rr = [r for r in reg if (r["h_um"], r["cls"], r["bin_lo"]) == k]
        best = min(rr, key=lambda r: r["rms_um"])
        tied = sorted(r["arm"] for r in rr if r["rms_lo"] <= best["rms_hi"] and r is not best)
        rows.append(dict(h_um=k[0], cls=k[1], bin_lo=k[2], bin_hi=best["bin_hi"],
                         best_arm=best["arm"], rms_um=best["rms_um"], rms_lo=best["rms_lo"],
                         rms_hi=best["rms_hi"], tied_with="+".join(tied)))
    return rows


def overall_best(F, beds=None):
    """Arm with the lowest area-weighted RMS over every clean face at lag 1 (of `beds`, default
    all), per h."""
    out = {}
    inbed = np.isin(F["bed"], beds) if beds else np.ones(len(F["bed"]), bool)
    for h in sorted(set(F["h_um"].tolist())):
        best, val = None, np.inf
        for arm in ARMS:
            m = (F["h_um"] == h) & (F["arm"] == arm) & (F["lag"] == 1) & inbed
            e = F["d_est_um"][m] - F["d_true_um"][m]
            ok = np.isfinite(e)
            w = F["area_um2"][m][ok]
            r = float(np.sqrt((w * e[ok] ** 2).sum() / w.sum()))
            if r < val:
                best, val = arm, r
        out[h] = best
    return out


def gbias(clean, overall, plane_best):
    """G-bias: on the zero-motion and translating-plane beds the mean signed face displacement
    (area-weighted per seed, then over seeds) lies within two standard errors of the truth."""
    rows = []
    for r in clean:
        if r["bed"] not in ("plane_static", "plane_translate", "plane_slow"):
            continue
        m, se = r["seed_mean_err_um"], r["seed_se_um"]
        ok = bool(abs(m) <= 2 * se) if np.isfinite(se) and se > 0 else bool(abs(m) < 1e-9)
        rows.append(dict(bed=r["bed"], h_um=r["h_um"], lag=r["lag"], arm=r["arm"],
                         best_overall=r["arm"] == overall[r["h_um"]],
                         best_plane=r["arm"] == plane_best[r["h_um"]],
                         true_d_um=r["abs_d_over_h_mean"] * r["h_um"], mean_err_um=m,
                         se_um=se, z=m / se if se and np.isfinite(se) and se > 0 else np.nan,
                         passed=ok))
    return rows


def area_time_check(states):
    """Relative error of the two-snapshot time-mean area on the clipped translating plane:
    exact mean of A(s) over the step (quartic through the 5 stored truth areas) against
    (A0 + A1 + sqrt(A0 A1)) / 3, and the displacement bias it implies (c = 4 um/interval)."""
    from ggm.motion.direct_d1 import time_mean_area
    A = np.array([st.faces.area[0] for st in states]) / UM ** 2
    p = np.polyfit(np.arange(len(A)), A, len(A) - 1)
    rows = []
    for lag in range(1, len(A)):
        r = [np.polyval(p, np.linspace(k, k + lag, 401)).mean()
             / time_mean_area(A[k], A[k + lag]) - 1 for k in range(len(A) - lag)]
        rows.append(dict(bed="plane_translate", lag=lag, true_d_um=4.0 * lag,
                         area_time_rel_err=float(np.mean(r)),
                         implied_bias_um=float(np.mean(r) * 4.0 * lag)))
    return rows


# ---------------------------------------------------------------------- plot
def plot(clean, reg, corr, overall, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    colors = dict(naive="#9e9e9e", crofton="#e8a33d", l1face="#7b61c9", l1local="#2a7ab0",
                  intercept13="#2f9e6e", smooth="#d4553a")
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.6))
    # (a) RMS vs |d|/h, all beds pooled, both spacings
    for arm in ARMS:
        for h, ls in ((4.0, "-"), (2.0, "--")):
            rr = [r for r in reg if r["arm"] == arm and r["cls"] == "all" and r["h_um"] == h]
            if not rr:
                continue
            x = [np.sqrt(max(r["bin_lo"], 0.08) * (r["bin_hi"] if r["bin_hi"] != "inf"
                                                     else 8.0)) for r in rr]
            ax[0].plot(x, [r["rms_um"] for r in rr], ls, marker="o", ms=3, color=colors[arm],
                       label=arm if h == 4.0 else None)
    ax[0].set_xscale("log"); ax[0].set_yscale("log")
    tk = [0.1, 0.25, 0.5, 1, 2, 4, 8]
    ax[0].set_xticks(tk, [f"{t:g}" for t in tk]); ax[0].minorticks_off()
    ax[0].set_xlabel("|d| / h (bin centre)"); ax[0].set_ylabel("face displacement RMS (um)")
    ax[0].set_title("(a) all beds pooled; solid h 4, dashed h 2 um", fontsize=10)
    ax[0].legend(fontsize=8, frameon=False)
    # (b) relative bias per bed at lag 1, h 4 and 2
    beds = [b for b in dict.fromkeys(r["bed"] for r in clean) if b != "plane_static"]
    wbar = 0.13
    for k, arm in enumerate(ARMS):
        for h, alpha in ((4.0, 1.0), (2.0, 0.45)):
            v = []
            for b in beds:
                r = [x for x in clean if x["bed"] == b and x["arm"] == arm and x["h_um"] == h
                     and x["lag"] == 1]
                v.append(r[0]["rel_bias"] if r else np.nan)
            off = (k - 2.5) * wbar
            ax[1].bar(np.arange(len(beds)) + off, v, wbar * (0.9 if h == 4.0 else 0.5),
                      color=colors[arm], alpha=alpha)
    ax[1].axhline(0, color="k", lw=0.6)
    ax[1].set_ylim(-0.12, 0.12)
    ax[1].set_xticks(range(len(beds)), [b.replace("t1_", "T1 ").replace("_", " ")
                                         for b in beds], rotation=40, ha="right", fontsize=8)
    ax[1].set_ylabel("relative bias (lag 1)")
    ax[1].set_title("(b) relative bias per bed; dark h 4, light h 2 um (naive off scale)",
                    fontsize=10)
    # (c) corruption at h 4: RMS per arm, sphere_shrink and voronoi
    levels = ["none", "noise 0.05", "noise 0.2", "missing 0.05", "missing 0.2"]
    for arm in ARMS:
        for b, ls in (("sphere_shrink", "-"), ("t1_voronoi", ":")):
            y = []
            for lv in levels:
                r = [x for x in corr if x["bed"] == b and x["arm"] == arm
                     and x["corruption"] == lv and x["lag"] == 1 and x["h_um"] == 4.0]
                y.append(r[0]["rms_um"] if r else np.nan)
            ax[2].plot(range(len(levels)), y, ls, marker="o", ms=3, color=colors[arm])
    ax[2].set_xticks(range(len(levels)), levels, rotation=30, ha="right", fontsize=8)
    ax[2].set_yscale("log"); ax[2].set_ylabel("face displacement RMS (um)")
    ax[2].set_title("(c) corrupted labels, h 4 um: solid sphere, dotted T1 Voronoi",
                    fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=110)


# ---------------------------------------------------------------------- io
def _fmt(v):
    if isinstance(v, (float, np.floating)):
        return "" if not np.isfinite(v) else float(f"{v:.5g}")
    return v


def write_csv(path, rows):
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        for r in rows:
            w.writerow({k: _fmt(v) for k, v in r.items()})


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--t0", default="runs/t0/gt")
    ap.add_argument("--t1", default="runs/t1")
    ap.add_argument("--out", default="runs/d1")
    ap.add_argument("--results", default=str(REPO / "docs/boundary_motion/results"))
    ap.add_argument("--seeds-t0", type=int, default=16)
    ap.add_argument("--seeds-t1", type=int, default=8)
    ap.add_argument("--seeds-corrupt", type=int, default=8)
    ap.add_argument("--spacings", default="4,2")
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--jobs", type=int, default=3)
    args = ap.parse_args()
    t_start = time.perf_counter()
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    res_dir = Path(args.results); res_dir.mkdir(parents=True, exist_ok=True)
    beds = load_beds(Path(args.t0), Path(args.t1))
    tasks = []
    for h in [float(x) for x in args.spacings.split(",")]:
        for name, st in beds.items():
            t1 = name.startswith("t1_")
            lags = (1, 2) if t1 else tuple(range(1, len(st)))
            tasks.append((name, st, h, args.seeds_t1 if t1 else args.seeds_t0, lags, None,
                          args.n_boot))
    for c in CORRUPT:
        for name in ("sphere_shrink", "plane_translate", "plane_static", "t1_voronoi"):
            tasks.append((name, beds[name], 4.0, args.seeds_corrupt, (1,), c, args.n_boot))
    # biggest first so the pool stays busy
    tasks.sort(key=lambda t: -(t[1][0].domain["hi"][0] if t[1][0].domain else 0.16)
               ** 3 / t[2] ** 3 * len(t[1]) * t[3])
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    summ, faces = [], []
    with Pool(args.jobs) as pool:
        for s, f in pool.imap_unordered(task, tasks):
            summ += s; faces += f
            print(f"{s[0]['bed']:16s} h {s[0]['h_um']:g} {s[0]['corruption']:13s} done "
                  f"at {time.perf_counter() - t_start:6.1f} s", flush=True)
    key = lambda r: (r["corruption"] != "none", r["corruption"], r["bed"], r["h_um"], r["lag"],
                     ARMS.index(r["arm"]))
    summ.sort(key=key)
    clean = [r for r in summ if r["corruption"] == "none"]
    write_csv(res_dir / "d1_summary.csv", clean)
    write_csv(res_dir / "d1_corrupt.csv", [r for r in summ if r["corruption"] != "none"
                                           or (r["h_um"] == 4.0 and r["lag"] == 1 and r["bed"]
                                               in ("sphere_shrink", "plane_translate",
                                                   "plane_static", "t1_voronoi"))])
    names = ("bed", "corruption", "h_um", "arm", "lag", "seed", "state", "i", "j", "area_um2",
             "d_true_um", "d_est_um")
    faces.sort(key=lambda f: f[:9])                 # arrival order varies with the pool
    with gzip.open(out / "faces.csv.gz", "wt") as fh:
        fh.write(",".join(names) + "\n")
        for f in faces:
            fh.write(",".join(str(x) for x in f) + "\n")
    F = {n: np.array([f[k] for f in faces]) for k, n in enumerate(names)}
    keep = F["corruption"] == "none"
    F = {n: v[keep] for n, v in F.items()}
    reg = regimes(F, n_boot=args.n_boot)
    write_csv(res_dir / "d1_regimes.csv", reg)
    best = best_arms(reg)
    write_csv(res_dir / "d1_best.csv", best)
    overall = overall_best(F)
    plane_best = overall_best(F, ["plane_translate", "plane_slow"])
    gb = gbias(clean, overall, plane_best)
    write_csv(res_dir / "d1_areatime.csv", area_time_check(beds["plane_translate"]))
    write_csv(res_dir / "d1_gbias.csv", gb)
    plot(clean, reg, [r for r in summ if r["corruption"] != "none"] + [
        r for r in clean if r["h_um"] == 4.0 and r["lag"] == 1], overall,
        res_dir / "d1_study.png")
    gate = dict(
        every_arm_scored=sorted({r["arm"] for r in clean}) == sorted(ARMS),
        beds=sorted({r["bed"] for r in clean}), spacings_um=sorted({r["h_um"] for r in clean}),
        best_arm_overall_lag1={str(h): a for h, a in overall.items()},
        best_arm_planes_lag1={str(h): a for h, a in plane_best.items()},
        gbias_lag1_plane_best_arm={f"{r['bed']} h{r['h_um']:g}": r["passed"] for r in gb
                                   if r["best_plane"] and r["lag"] == 1},
        gbias_lag1_overall_best_arm={f"{r['bed']} h{r['h_um']:g}": r["passed"] for r in gb
                                     if r["best_overall"] and r["lag"] == 1},
        gbias_plane_best_arm_all_lags_pass=all(r["passed"] for r in gb if r["best_plane"]),
        runtime_under_30_min=(time.perf_counter() - t_start) < 1800)
    (res_dir / "d1_gate.json").write_text(json.dumps(gate, indent=1) + "\n")
    print(json.dumps(gate, indent=1))
    print(f"runtime {time.perf_counter() - t_start:.1f} s")


if __name__ == "__main__":
    main()
