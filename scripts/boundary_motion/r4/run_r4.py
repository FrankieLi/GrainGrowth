"""R4 runs: registration arms R0-R5 on imposed rigid motions (plan step R4).

Design, fixed before any registration was scored (D-20261130-N93); nothing is tuned here.

Beds (`beds_r4.py`): t0_saddle, t1_four_grains, t1_voronoi, t1v_voronoi_driven, cyl_anneal0.
One interval per bed (states 0 -> 1; the saddle is static, state 0 -> state 0).

Spacings: cubic 4 um (c4) and 4 x 2.3 x 2.3 um (a4, z the coarse axis as in Anneal0).
Centre sampling, no label noise.

Draws per (bed, spacing): draw 0 imposes no motion (control); draws 1-3 impose a random
rigid motion: translation uniform in +-4 voxels per axis, rotation about z (the cylinder
axis) uniform in +-3 deg, tilts about y and x uniform in +-0.5 deg, about the grid centre.
State A gets a random sub-voxel placement; state B the same placement plus the motion.
Streams: numpy default_rng([bed index, spacing index, draw, 4]).

Arms (python/ggm/motion/register.py):
- R0 whole-voxel translation, least label mismatch (search +-6 voxels).
- R1 R0 + sub-voxel translation: Nelder-Mead on the continuous criterion of
  register.EdgeProblem (blurred boundary density, sigma = 1 largest voxel side, cubic
  splines; at most 80 000 points drawn once per task). The trilinear label mismatch is
  recorded beside it as a diagnostic (it locks onto whole voxels, N94).
- R2 R1 + rotation (6 freedoms).
- R3 cylinder exterior (axis, 4 freedoms) + mismatch for psi and h; cylinder bed only.
- R4 R3 (cylinder) or R2 (box beds), then least squares on per-triangle mesh displacements,
  two passes: psi and h with the cylinder (2 x 2), all 6 freedoms otherwise. Triangles with
  |d| above 5 voxels (largest side) are dropped.
- R5 rotation from lattice orientations of the grains present in both states (random
  orientations per grain, per-grain noise 0.05 deg rms per axis, random cubic operator),
  weighted by voxel count; translation: the exterior axis (cylinder) and least squares on
  the rest (axial shift; all 3 on box beds), two passes.
- exact: the imposed transform (reference for the face-displacement clause).

Face displacement after registration: S1's default, mesh lap ray (R2 s = 0.5 h, h the
largest voxel side; production mesher sizes, --init centroid); B's smoothed mesh is mapped
into A's frame by the inverse transform. Truth: the bed's face table.

Residual-rigid-motion check (register.rigid_fit): 6-freedom least-squares rigid part of the
per-triangle displacements, covariance from 400 bootstrap resamples over (face, 32 um cube)
blocks; flagged when chi2 (6 dof) > 12.59 (95%). Run at exact registration, at exact plus a
deliberate 0.5 um shift along a random unit vector (per draw; also 1 and 2 um, added after
the first smoke run to locate the detectable size), and after every arm.

Realised rigid part of the true motion ("truth-field"): the same fit on the true face
displacements placed on A's triangles; the floor for any registration from the grains.

Lattice-noise sensitivity (rotation only): R5's lattice rotation at 0.1 and 0.2 deg.

Writes runs/r4/{reg,faces,check}_<bed>.csv.gz; `analyse_r4.py` makes the results.
Reproduce (each bed is one run, 3 workers):
    uv run --group dev python -W ignore scripts/boundary_motion/r4/run_r4.py --beds <bed>
"""
from __future__ import annotations

import argparse
import gzip
import os
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).resolve().parent))
import beds_r4 as B  # noqa: E402

from ggm.motion import recon_r2 as Q  # noqa: E402
from ggm.motion import register as G  # noqa: E402

UM = 1e-3
HKEYS = {"c4": (4.0, 4.0, 4.0), "a4": (4.0, 2.3, 2.3)}
DRAWS = (0, 1, 2, 3)
MAX_T_VOX = 4.0
MAX_PSI_DEG = 3.0
MAX_TILT_DEG = 0.5
S_OVER_H = 0.5
OUTLIER_VOX = 5.0
LATTICE_NOISE_DEG = 0.05
LATTICE_SENS = (0.1, 0.2)
CHECK_SHIFTS = (0.5 * UM, 1.0 * UM, 2.0 * UM)   # 0.5 is the gate; 1, 2 show the floor
CHECK_CELL = 32 * UM
N_BOOT = 400
CHI2_6 = 12.592
CHI2_3 = 7.815
N_BAND = 80_000
SIGMA_H = 1.0


def motion(bed, hkey, draw):
    rng = np.random.default_rng([B.ALL_BEDS.index(bed), list(HKEYS).index(hkey), draw, 4])
    sp = np.asarray(HKEYS[hkey]) * UM
    place = rng.uniform(0, 1, 3) * sp
    if draw == 0:
        t, rv = np.zeros(3), np.zeros(3)
    else:
        t = rng.uniform(-MAX_T_VOX, MAX_T_VOX, 3) * sp
        rv = np.array([rng.uniform(-MAX_PSI_DEG, MAX_PSI_DEG),
                       rng.uniform(-MAX_TILT_DEG, MAX_TILT_DEG),
                       rng.uniform(-MAX_TILT_DEG, MAX_TILT_DEG)])
    u = rng.normal(size=3)
    return place, t, rv, u / np.linalg.norm(u), rng


def residual_check(SA, SB, T, centre, tag, seed):
    F = G.patch_displacements(SA, G.transform_mesh(SB, T.inverse()))
    units = G.block_units(F, CHECK_CELL)
    r = G.rigid_fit(F, centre, n_boot=N_BOOT, seed=seed, units=units)
    th, C = r["theta"], r["cov"]
    chi3 = float(th[:3] @ np.linalg.pinv(C[:3, :3]) @ th[:3])
    return dict(case=tag, chi2_6=r["chi2"], chi2_3=chi3, flag6=int(r["chi2"] > CHI2_6),
                flag3=int(chi3 > CHI2_3), n_units=r["n_units"],
                db_um=np.linalg.norm(th[:3]) / UM, dw_deg=np.degrees(np.linalg.norm(th[3:])),
                **{f"db{k}_um": th[k] / UM for k in range(3)},
                **{f"se_db{k}_um": r["se"][k] / UM for k in range(3)},
                **{f"dw{k}_deg": np.degrees(th[3 + k]) for k in range(3)},
                **{f"se_dw{k}_deg": np.degrees(r["se"][3 + k]) for k in range(3)})


def task(args):
    bed_name, hkey, draw, runs = args
    bed = B.load_bed(bed_name, Path(runs))
    sp = np.asarray(HKEYS[hkey]) * UM
    hmax = float(sp.max())
    place, t, rv, u_check, rng = motion(bed_name, hkey, draw)
    centre0 = 0.5 * (bed.lo + bed.hi)
    PA = G.Rigid(np.eye(3), place)
    PB = G.Rigid.from_motion(rv, place + t, centre0)
    T_true = PB.compose(PA.inverse())
    A = B.measure(bed.src_a, bed.lo, bed.hi, sp, rigid_shift=tuple(place))
    Bv = B.measure(bed.src_b, bed.lo, bed.hi, sp, rigid_shift=tuple(place + t),
                   rigid_rotvec_deg=tuple(rv), rigid_center=tuple(centre0))
    la, lb = A.labels, Bv.labels
    lab_pts = A.origin + np.argwhere(la > 0) * A.spacing
    c_sample = lab_pts.mean(0)
    arms, info = {}, {}
    arms["R0"], info["R0"] = G.register_r0(la, lb, A.spacing)
    P = G.EdgeProblem.build(la, lb, A.spacing, A.origin, arms["R0"], sigma_h=SIGMA_H,
                            max_points=N_BAND, seed=draw)
    LM = G.MismatchProblem.build(la, lb, A.spacing, A.origin)     # diagnostic only
    arms["R1"], info["R1"] = G.register_continuous(P, arms["R0"], "trans")
    arms["R2"], info["R2"] = G.register_continuous(P, arms["R1"], "all")
    # meshes (needed by R4, R5 and the scoring)
    SA = dict(Q.smooth(Q.split_faces(Q.mesh_r2(A)), (S_OVER_H,), arm="lap"))[S_OVER_H]
    SB = dict(Q.smooth(Q.split_faces(Q.mesh_r2(Bv)), (S_OVER_H,), arm="lap"))[S_OVER_H]
    nA = None
    if bed.axis_bed:
        ca = G.fit_cylinder(G.exterior_points(la, A.spacing, A.origin))
        cb = G.fit_cylinder(G.exterior_points(lb, Bv.spacing, Bv.origin))
        arms["R3"], info["R3"] = G.register_r3(P, ca, cb, arms["R1"])
        info["R3"].update(radius_a_um=ca.radius / UM, radius_b_um=cb.radius / UM,
                          rms_a_um=ca.rms / UM, rms_b_um=cb.rms / UM)
        ls_c, ls_axis, start = ca.point, ca.axis, arms["R3"]
    else:
        ls_c, ls_axis, start = P.centre, None, arms["R2"]
    arms["R4"], info["R4"] = G.refine_ls(SA, SB, start, ls_c, ls_axis, iters=2,
                                         outlier=OUTLIER_VOX * hmax)
    # R5: lattice rotation
    ga_ids = np.intersect1d(np.unique(la[la > 0]), np.unique(lb[lb > 0]))
    orng = np.random.default_rng([B.ALL_BEDS.index(bed_name), 77])
    allG = Rotation.random(int(bed.grain_ids.max()) + 1, random_state=orng).as_matrix()
    GA = allG[ga_ids]
    wts = np.bincount(la.ravel(), minlength=int(bed.grain_ids.max()) + 1)[ga_ids]
    GB = G.moved_orientations(GA, T_true.rot, LATTICE_NOISE_DEG, rng)
    rotL, info_l = G.lattice_rotation(GA, GB, arms["R4"].rot, wts)
    if bed.axis_bed:
        h0 = float(cb.axis @ (arms["R4"].apply(ca.point) - cb.point))
        T5 = G.Rigid(rotL, cb.point + h0 * cb.axis - rotL @ ca.point)
    else:
        T5 = G.Rigid(rotL, arms["R4"].apply(P.centre) - rotL @ P.centre)
    arms["R5"], info["R5"] = G.refine_ls(SA, SB, T5, ls_c, ls_axis, iters=2,
                                         outlier=OUTLIER_VOX * hmax, rot_fixed=True)
    info["R5"].update(info_l)
    sens = []
    for nz in LATTICE_SENS:
        srng = np.random.default_rng([B.ALL_BEDS.index(bed_name), list(HKEYS).index(hkey), draw,
                                      int(nz * 1000)])
        r_s, _ = G.lattice_rotation(GA, G.moved_orientations(GA, T_true.rot, nz, srng),
                                    arms["R4"].rot, wts)
        sens.append((nz, float(np.degrees(Rotation.from_matrix(r_s @ T_true.rot.T).magnitude()))))
    arms["exact"] = T_true
    # ---- rows
    key = (bed_name, hkey, draw)
    imposed = dict(t_z_um=t[0] / UM, t_y_um=t[1] / UM, t_x_um=t[2] / UM, rv_z_deg=rv[0],
                   rv_y_deg=rv[1], rv_x_deg=rv[2])
    reg, faces, checks = [], [], []
    tidx = bed.truth
    for name, T in arms.items():
        e = G.compare(T, T_true, c_sample, lab_pts)
        rvec = (T.compose(T_true.inverse())).rotvec_deg()
        reg.append(dict(bed=bed_name, hkey=hkey, draw=draw, arm=name,
                        rot_err_deg=e["rot_err_deg"], centre_err_um=e["centre_err"] / UM,
                        max_err_um=e["max_err"] / UM, err_rv_z_deg=rvec[0],
                        err_rv_y_deg=rvec[1], err_rv_x_deg=rvec[2],
                        edge_crit=P.value(T), label_mismatch=LM.value(T), **imposed))
        out, _ = Q.displacement(SA, G.transform_mesh(SB, T.inverse()), name=name)
        o = out["ray"]
        for (i, j), d in zip(o.face_pair.tolist(), o.face_displacement):
            if (i, j) in tidx:
                dt, ar = tidx[(i, j)]
                faces.append(dict(bed=bed_name, hkey=hkey, draw=draw, arm=name, i=i, j=j,
                                  area_um2=ar / UM ** 2, d_true_um=dt / UM, d_est_um=d / UM))
        if name != "exact":
            checks.append(dict(bed=bed_name, hkey=hkey, draw=draw,
                               **residual_check(SA, SB, T, c_sample, name, 1000 + draw)))
    checks.append(dict(bed=bed_name, hkey=hkey, draw=draw,
                       **residual_check(SA, SB, T_true, c_sample, "exact", 2000 + draw)))
    # the realised rigid part of the true motion, on A's mesh (truth per face on its triangles)
    F0 = G.patch_displacements(SA, G.transform_mesh(SB, T_true.inverse()))
    dtrue = np.array([tidx.get(tuple(p), (np.nan,))[0] for p in F0.pairs.tolist()])
    Ft = G.PatchField(F0.y, F0.n, F0.w, F0.face, dtrue[F0.face], F0.pairs)
    rt = G.rigid_fit(Ft, c_sample, n_boot=N_BOOT, seed=4000 + draw,
                     units=G.block_units(Ft, CHECK_CELL))
    checks.append(dict(bed=bed_name, hkey=hkey, draw=draw, case="truth-field",
                       chi2_6=rt["chi2"], chi2_3=np.nan, flag6=int(rt["chi2"] > CHI2_6),
                       flag3=-1, n_units=rt["n_units"],
                       db_um=np.linalg.norm(rt["theta"][:3]) / UM,
                       dw_deg=np.degrees(np.linalg.norm(rt["theta"][3:])),
                       **{f"db{k}_um": rt["theta"][k] / UM for k in range(3)},
                       **{f"se_db{k}_um": rt["se"][k] / UM for k in range(3)},
                       **{f"dw{k}_deg": np.degrees(rt["theta"][3 + k]) for k in range(3)},
                       **{f"se_dw{k}_deg": np.degrees(rt["se"][3 + k]) for k in range(3)}))
    for k, sh in enumerate(CHECK_SHIFTS):
        dev = T_true.compose(G.small_motion(np.zeros(3), sh * u_check, c_sample))
        checks.append(dict(bed=bed_name, hkey=hkey, draw=draw,
                           **residual_check(SA, SB, dev, c_sample, f"exact+{sh / UM:g}um",
                                            3000 + 10 * draw + k)))
    for nz, err in sens:
        reg.append(dict(bed=bed_name, hkey=hkey, draw=draw, arm=f"R5-lattice-{nz:g}deg",
                        rot_err_deg=err, centre_err_um=np.nan, max_err_um=np.nan,
                        err_rv_z_deg=np.nan, err_rv_y_deg=np.nan, err_rv_x_deg=np.nan,
                        edge_crit=np.nan, label_mismatch=np.nan, **imposed))
    return reg, faces, checks


def _fmt(v):
    if isinstance(v, (float, np.floating)):
        return "" if not np.isfinite(v) else repr(float(f"{v:.6g}"))
    return str(v)


def write_gz(path, rows):
    cols = list(rows[0])
    with gzip.open(path, "wt") as f:
        f.write(",".join(cols) + "\n")
        for r in rows:
            f.write(",".join(_fmt(r[c]) for c in cols) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--beds", default=",".join(B.BEDS))
    ap.add_argument("--hkeys", default=",".join(HKEYS))
    ap.add_argument("--draws", default=",".join(map(str, DRAWS)))
    ap.add_argument("--runs", default="runs")
    ap.add_argument("--jobs", type=int, default=3)
    a = ap.parse_args()
    out = Path(a.runs) / "r4"
    out.mkdir(parents=True, exist_ok=True)
    for bed in a.beds.split(","):
        B.load_bed(bed, Path(a.runs))                     # build caches once
        tasks = [(bed, hk, int(d), a.runs) for hk in a.hkeys.split(",")
                 for d in a.draws.split(",")]
        t0 = time.perf_counter()
        with Pool(min(a.jobs, len(tasks))) as pool:
            res = pool.map(task, tasks, chunksize=1)
        reg = [r for x in res for r in x[0]]
        faces = [r for x in res for r in x[1]]
        checks = [r for x in res for r in x[2]]
        write_gz(out / f"reg_{bed}.csv.gz", reg)
        write_gz(out / f"faces_{bed}.csv.gz", faces)
        write_gz(out / f"check_{bed}.csv.gz", checks)
        print(f"{bed}: {len(tasks)} tasks, {time.perf_counter() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    main()
