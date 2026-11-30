# R4 findings: registration arms

Branch `feature/boundary-motion-r4`. Decisions D-20261130-N93 (design, fixed before scoring),
N94 (continuous criterion), N95 (gate verdict, default arm) and N96 (post-hoc larger cylinder).
The registration runs took about 4 minutes on 3 cores for the five beds. The post-hoc bed took
9 minutes. The reproduction rerun took 2 minutes, and the analysis a few seconds.

![R4 study](results/r4_study.png)

Panels:
- (a) Displacement error at the sample centroid, every draw. The black crosses mark the
  realised rigid part of the true motion.
- (b) Rotation error, every draw.
- (c) Face RMS error after registration divided by that with exact registration, with 95%
  intervals.
- (d) The residual-rigid-motion check (chi2, 6 dof).

Dashed lines mark the G-reg tolerances.

## Verdict

G-reg is not met as written (`results/r4_gate.json`). The best arm is R5 (N95):
- Rotation from the lattice orientations of matched grains.
- Transverse position from the exterior axis.
- Axial shift by least squares on the per-triangle mesh displacements.

| clause | rule as fixed (analyse_r4.py) | result | pass |
|---|---|---|---|
| 1 recovery | best arm: every draw within 0.05 deg and 1 um at the centroid, on every (bed, spacing) | R5 passes cyl_anneal0 at c4 (0.010 deg, 0.21 um) and a4 (0.014 deg, 0.19 um); it fails the other 8 cells (below) | no |
| 2 residual check | flags exact + 0.5 um in >= 90% of tasks; flags exact in <= 10% | 32/40 (80%) and 26/40 (65%); on the cylinder 0/8 and 0/8 | no |
| 3 face displacement | best arm RMS <= 1.10 x exact on every (bed, spacing) | R5 cylinder 1.043 [1.027, 1.063] (c4), 1.028 [1.016, 1.067] (a4); box networks 3.4-7.4 | no |
| 4 compute | under an hour | about 20 minutes in all, on at most 3 cores | yes |

Why the box beds fail. On these beds the true face displacements themselves carry a rigid part
("truth-field" in `r4_floor.csv`: the 6-freedom fit of the true displacements on A's
triangles):

| bed | rigid part of the true motion | chi2 |
|---|---|---|
| T1 four grains | 1.35-1.36 um | 3102-4120 |
| T1 Voronoi | 1.87-1.88 um | 124-155 |
| T1v driven Voronoi | 1.96-1.99 um | 166-211 |

Every arm that reads translation from the grains absorbs this rigid part (R2, R4 and R5 all
sit at 1.6-2.4 um): grain-only registration is ill-posed on these beds (4-9 grains, 6-25 faces,
walls pulling the faces, motion far from isotropic). Review checked that dropping triangles
within 16-48 um of the walls leaves it (1.69-1.87 um on the Voronoi, 1.35-1.37 um on the four
grains). The exact floor for R4 and R5 is the rigid part of the *measured* displacement field
at exact registration (the "exact" check rows): R5's centroid error matches it draw by draw to
0.02 um; it is the truth-field part plus a mesh-error rigid part of up to +-0.4 um. The box beds
do show their walls (5-11% unlabelled voxels), so a plane-exterior arm like R3 would probably
recover their translation; that was not tried.

The saddle constrains its in-plane freedoms only through its curvature (R2 drifts to 4 deg
and 9 um). It has 2 grains, so R5's lattice noise reaches 0.12 deg.

On the Anneal0-like cylinder (115 grains, 481 faces, driven, isotropic in expectation), R5
passes clauses 1 and 3 at both spacings. The residual check there passes at zero but cannot
see 0.5 um. Its standard error is 0.28 um, the same as the scatter of the motion's own rigid
part (0.27 um).

## Recovery (`results/r4_recovery.csv`)

Each cell gives the largest rotation error (deg) / largest centroid error (um) over the 4
draws. "pass" means both are within tolerance. cyl_anneal0_x2 is post hoc (N96).

| bed, c4 | R0 | R1 | R2 | R3 | R4 | R5 |
|---|---|---|---|---|---|---|
| t0_saddle | 1.04 / 4.4 | 1.04 / 0.759 | 4.06 / 9.02 | - | 6.78 / 14.8 | 0.12 / 0.336 |
| t1_four_grains | 2.71 / 5.15 | 2.71 / 4 | 0.425 / 2.41 | - | 0.286 / 1.68 | 0.0532 / 1.72 |
| t1_voronoi | 2.12 / 2.77 | 2.12 / 2.25 | 0.139 / 2.08 | - | 0.13 / 2.25 | 0.0438 / 2.26 |
| t1v_voronoi_driven | 2.13 / 2.88 | 2.13 / 1.91 | 1.37 / 2.35 | - | 1.06 / 2.2 | 0.0508 / 1.92 |
| cyl_anneal0 | 2.38 / 2 | 2.38 / 0.714 | 0.422 / 0.711 | 0.298 / 0.481 | 0.104 / 0.207 | 0.0101 / 0.206 pass |
| cyl_anneal0_x2 | 1.97 / 2.4 | 1.97 / 0.576 | 0.317 / 0.4 | 0.458 / 0.353 | 0.456 / 0.412 | 0.00606 / 0.416 pass |

| bed, a4 (4 x 2.3 x 2.3) | R0 | R1 | R2 | R3 | R4 | R5 |
|---|---|---|---|---|---|---|
| t0_saddle | 3.01 / 3.03 | 3.01 / 1.29 | 3.88 / 8.71 | - | 1.58 / 3.67 | 0.0732 / 0.146 |
| t1_four_grains | 0.998 / 3.43 | 0.998 / 2.73 | 0.547 / 2.39 | - | 0.284 / 1.63 | 0.0522 / 1.7 |
| t1_voronoi | 2.68 / 3.65 | 2.68 / 2.31 | 0.219 / 1.64 | - | 0.106 / 1.87 | 0.0395 / 1.87 |
| t1v_voronoi_driven | 2.08 / 4.21 | 2.08 / 2.19 | 1.44 / 1.87 | - | 1.09 / 2.13 | 0.0515 / 1.8 |
| cyl_anneal0 | 3.01 / 2.47 | 3.01 / 1.05 | 0.409 / 0.972 | 0.238 / 0.699 | 0.0786 / 0.192 | 0.0143 / 0.192 pass |
| cyl_anneal0_x2 | 2.93 / 2.24 | 2.93 / 0.972 | 0.336 / 0.48 | 0.488 / 0.426 | 0.487 / 0.353 | 0.00547 / 0.351 pass |

Reading:
- R0 (the 2021 whole-voxel method) leaves 2-5 um and 1-3 deg. It has no rotation, and the
  draws impose up to 3 deg. On zero-motion draws it is exact.
- On the cylinder, each step adds accuracy: R1 brings the centroid to 0.7-1.1 um, R2 the
  rotation to 0.4 deg, R3 to 0.24-0.30 deg and R4 to 0.08-0.10 deg. Only R5 gets below
  0.05 deg.
- R4 vs R5 on the cylinder: a tie on the centroid (0.21 vs 0.21 um, c4) and on face
  displacement (below). R5 wins on rotation by a factor of 7-10.
- R5's rotation error is lattice noise / sqrt(grains): 0.04-0.05 deg with 4-9 grains,
  0.01 deg with 115 and 0.006 deg with 517. Sensitivity at 0.1 and 0.2 deg per grain on the
  cylinder: 0.021 and 0.050 deg (c4), 0.034 and 0.035 deg (a4) (rows `R5-lattice-*`).
- cyl_anneal0_x2: the exterior leaves the measured grid in draws 2-3 (118-139 labelled
  voxels on the lateral grid faces, at c4). The 28 um margin is too small for +-16 um shifts
  plus a 3 deg rotation at radius 268 um. The exterior fit then tilts by 0.40-0.46 deg, so the
  0.40-0.49 deg R3/R4 errors there are a bed artefact. R5 does not use the exterior tilt.
- The cylinder fit alone tilts by 0.01-0.10 deg on cyl_anneal0 (128 um tall, wander 4% per
  state). That is the floor of R3/R4's tilt.

## Face displacement after registration (`results/r4_facedisp.csv`)

Ratio = area-weighted RMS face error (mesh lap ray, S1's default) of the arm divided by that
with the exact transform, on the same faces. Brackets give the 95% bootstrap interval:
1000 resamples over draws, then faces; pooled rows resample over (bed, draw).

| bed | h | exact RMS (um) | faces | R0 | R2 | R3 | R4 | R5 |
|---|---|---|---|---|---|---|---|---|
| t0_saddle | c4 | 0.0276 | 4 | 21.9 [8.21, 24.8] | 1.97 [0.206, 2.14] | - | 1.44 [0.0372, 1.72] | 0.127 [0.0895, 0.133] |
| t0_saddle | a4 | 0.0167 | 4 | 53.7 [14.7, 105] | 2.4 [0.744, 2.78] | - | 0.48 [0.394, 0.685] | 0.427 [0.196, 0.579] |
| t1_four_grains | c4 | 0.239 | 24 | 11.1 [4.93, 18.7] | 5.6 [3.69, 11.3] | - | 3.51 [2.3, 6.9] | 3.42 [2.22, 6.68] |
| t1_four_grains | a4 | 0.181 | 24 | 7.25 [2.35, 14.2] | 7.28 [4.8, 12.1] | - | 4.49 [3.14, 7.36] | 4.46 [3.37, 7.11] |
| t1_voronoi | c4 | 0.246 | 100 | 6.53 [5.15, 8.08] | 3.71 [2.95, 6.57] | - | 4.12 [3.26, 6.84] | 4.1 [3.31, 7.15] |
| t1_voronoi | a4 | 0.137 | 100 | 18.2 [12.9, 32.2] | 6.25 [4.35, 12.5] | - | 7.4 [5.13, 14.9] | 7.37 [5.29, 14.9] |
| t1v_voronoi_driven | c4 | 0.264 | 100 | 7.05 [4.2, 9.95] | 6 [4.69, 8.11] | - | 5.34 [4.06, 7.57] | 3.82 [2.99, 5.5] |
| t1v_voronoi_driven | a4 | 0.2 | 100 | 10.3 [5.26, 17.8] | 7.89 [5.12, 13.8] | - | 7.11 [4.59, 12.6] | 5.03 [3.46, 8.57] |
| cyl_anneal0 | c4 | 0.38 | 1815 | 4.21 [2.39, 5.84] | 1.65 [1.55, 1.77] | 1.33 [1.24, 1.43] | 1.05 [1.03, 1.08] | 1.04 [1.03, 1.06] |
| cyl_anneal0 | a4 | 0.51 | 1836 | 4.4 [2.88, 6.77] | 1.49 [1.25, 2.05] | 1.27 [1.16, 1.58] | 1.03 [1.02, 1.08] | 1.03 [1.02, 1.07] |
| cyl_anneal0_x2 (post hoc) | c4 | 0.525 | 7273 | 4.11 [1.89, 6.19] | 1.25 [1.16, 1.39] | 1.3 [1.07, 1.5] | 1.31 [1.08, 1.5] | 1.07 [1.04, 1.1] |
| cyl_anneal0_x2 (post hoc) | a4 | 1.14 | 7217 | 3.35 [1.1, 10.6] | 1.06 [1, 1.39] | 1.04 [1, 1.13] | 1.05 [1.01, 1.15] | 1.01 [0.994, 1.09] |
| pooled, 5 beds | c4 | 0.299 | 2043 | 6.15 [4.46, 8.18] | 3.64 [2.72, 4.95] | 1.33 (cylinder only) | 3.1 [2.17, 4.36] | 2.65 [1.97, 3.7] |
| pooled, 5 beds | a4 | 0.331 | 2064 | 6.4 [4.25, 11.4] | 3.32 [2.16, 6.46] | 1.27 (cylinder only) | 2.87 [1.75, 5.71] | 2.47 [1.65, 4.87] |

R1 is in the CSV (close to R0 on face displacement wherever rotation was imposed).

Notes on reading this table:
- On the saddle, one static face makes the intervals meaningless (4 values), and the exact
  RMS is mesh bias of 0.02-0.03 um. R4 and R5 come out below exact because the least squares
  absorb that bias.
- On the cylinder, R4 and R5 tie: the intervals overlap at both spacings.

## Residual-rigid-motion check (`results/r4_check.csv`)

Method: a 6-freedom least-squares rigid part of the per-triangle displacements, with a
covariance from 400 bootstrap resamples over (face, 32 um cube) blocks. A task is flagged when
chi2 (6 dof) > 12.59.

| bed | exact | exact + 0.5 um | + 1 um | + 2 um | truth-field | SE of shift (um) |
|---|---|---|---|---|---|---|
| t0_saddle | 2/8 | 8/8 | 8/8 | 8/8 | 0/8 (no motion) | 0.69 |
| t1_four_grains | 8/8 | 8/8 | 8/8 | 8/8 | 8/8 | 0.16 |
| t1_voronoi | 8/8 | 8/8 | 8/8 | 8/8 | 8/8 | 0.16 |
| t1v_voronoi_driven | 8/8 | 8/8 | 8/8 | 8/8 | 8/8 | 0.27 |
| cyl_anneal0 | 0/8 | 0/8 | 5/8 | 8/8 | 0/8 | 0.28 |
| cyl_anneal0_x2 (post hoc) | 0/8 | 3/8 | 7/8 | 8/8 | 0/8 | 0.17 |
| all five beds | 26/40 | 32/40 | 37/40 | 40/40 | 24/40 | 0.37 |

What the flags mean:
- On the box networks the check is right to flag exact registration: the truth itself
  carries 1.35-1.99 um of rigid motion.
- On the saddle, the 6-freedom fit on a single, nearly flat face is ill-conditioned along the
  face (standard error 0.69 um).

On the cylinder, the check's floor is the scatter of the motion's own rigid part. That floor
falls from 0.28 to 0.17 um when the faces grow 3.5-fold (x2), roughly as 1/sqrt(faces).

After each arm, on cyl_anneal0:

| arm | R0 | R1 | R2 | R3 | R4 | R5 |
|---|---|---|---|---|---|---|
| flagged | 6/8 | 6/8 | 0/8 | 0/8 | 0/8 | 0/8 |

The check is not independent of R4 and R5, whose least squares remove the rigid part by
construction (R4 is flagged in 2 of 40 tasks overall). The deliberate residual is a pure shift,
but the gate uses the 6-freedom chi2; the 3-freedom (translation) chi2 is computed in
`run_r4.py` but not reported, and would have more power.

## Criterion for the continuous arms (N94)

Moving from whole-voxel R0 to sub-voxel R1-R3 needs a continuous criterion. A trilinear
interpolation of centre-sampled labels makes the label mismatch lowest at whole-voxel shifts.

Evidence on the static saddle (`r4_recovery_draws.csv`, column `label_mismatch`): the
mismatch at R0's integer shift is below that at the exact transform in all 6 moving draws, for
example 0.0127 vs 0.0257 (c4, draw 1).

The arms instead minimise the mean squared difference of Gaussian-blurred boundary density:
- sigma = 1 largest voxel side, cubic B-spline interpolation;
- points at least 3 sigma + 1 voxel from A's grid faces, at most 80 000 per task.

On the saddle this criterion at the exact transform is below its value at R0 in 6 of 6 moving
draws (column `edge_crit`).

## Design (N93; `scripts/boundary_motion/r4/run_r4.py` docstring)

Beds:
- t0_saddle: static, one face.
- t1_four_grains and t1_voronoi: curvature flow, states 0 -> 1.
- t1v_voronoi_driven.
- cyl_anneal0: a power diagram of 150 seeds clipped to a 120 um cylinder (115 grains in the
  measured 128 um). Weights driven by normal draws give an exact face shift
  d = (dw_i - dw_j) / (2 |s_j - s_i|), rms 4.1 um (v dt / h about 1). The exterior radius
  wanders by 4% rms, independently per state. There is no end face or fiducial.

Sampling: h 4 um cubic (c4) and 4 x 2.3 x 2.3 um (a4); centre sampling, no label noise.

Draws: 4 per cell. Draw 0 imposes no motion. Draws 1-3 impose +-4 voxels per axis, +-3 deg
about z and +-0.5 deg tilts. A random sub-voxel placement is common to both states.

Arms:
- R3 and the axis-only least squares apply to the cylinder beds only.
- On box beds, R4 = R2 plus 6-freedom least squares, and R5 = lattice rotation plus
  3-freedom least squares.
- Lattice noise is 0.05 deg rms per axis per grain, with random cubic operators and random
  orientations per grain.
- Least squares drop triangles with |d| > 5 voxels and run 2 passes.

The 1 and 2 um check levels were added after one smoke run; cyl_anneal0_x2 was added after
the gate was computed (N96). Its rows are reported but enter neither the gate nor the pooled
or "all" rows, and its bootstrap uses its own stream.

Reproducibility:
- Rerunning t1_four_grains and cyl_anneal0 reproduced the run files byte for byte
  (decompressed). The mesher is deterministic with its fixed seed.
- Rerunning the analysis reproduced all seven results files byte for byte.
- Adding the x2 bed left every pre-registered row unchanged.

## Recommendation

Use R5 for Anneal0:
- the lattice rotation from matched grains;
- the transverse position from the fitted exterior axis;
- the axial shift from least squares on the face displacements;
- then the residual check.

Without orientations, use R4. Expect about 0.1 deg of rotation error on a bed of this size,
coming from the 0.01-0.10 deg tilt of the exterior fit and the scatter of psi.

Scaling the cylinder results by sqrt(faces) (115 grains in the bed, about 2430 in Anneal0)
predicts a check standard error of about 0.06 um and a translation floor of the same order on
Anneal0. This is a prediction, not tested.

## Reproduce

```bash
uv run --group dev python -W ignore scripts/boundary_motion/t0/run_bed.py --out runs/t0 \
    --results runs/t0/results
uv run --group dev python -W ignore scripts/boundary_motion/t1/run_t1.py --out runs/t1 \
    --results runs/t1/results --only four_grains,voronoi
uv run --group dev python -W ignore scripts/boundary_motion/t1v/run_t1v.py --out runs/t1v \
    --only driven --jobs 1 --results runs/t1v/results
uv run --group dev python -W ignore scripts/boundary_motion/r4/run_r4.py
uv run --group dev python -W ignore scripts/boundary_motion/r4/run_r4.py --beds cyl_anneal0_x2
uv run --group dev python -W ignore scripts/boundary_motion/r4/analyse_r4.py
uv run --group dev pytest -q tests
```

Code:
- `python/ggm/motion/register.py`
- `scripts/boundary_motion/r4/{beds_r4,run_r4,analyse_r4}.py`
- `tests/motion/test_register.py` (6 tests; 144 in the suite)

## Open items

- Frankie to rule on G-reg (N95). Should recovery be judged against the realised rigid part of
  the measured field at exact registration (per draw), or on many-grain isotropic beds only? As written it
  cannot pass on 4-9-grain box networks for any arm without a fiducial.
- The 0.5 um check level is below the floor on beds of this size. Test it on a bed of Anneal0
  size, or on Anneal0 itself under E0/E1, where the predicted standard error is 0.06 um.
- Lattice noise is per grain and independent. A systematic calibration rotation between
  scans is not modelled; it would pass straight into R5.
- The cylinder exterior gives 0.01-0.10 deg of tilt noise at 128 um height. Anneal0 is
  280 um tall, so expect less. The x2 bed's 28 um margin let the exterior leave the grid.
- The anisotropic mesh face error on cyl_anneal0_x2 is 1.14 um against 0.53 um at c4 (0.51
  vs 0.38 on cyl_anneal0). Not investigated: it affects the exact reference, not the ratios.
- The joint fit of transform and modes (v1 gap 1) waits for M1, as planned.
- No label noise or missing voxels were applied. Those were R2's/S1's subject, not R4's.

## Gate restated by Frankie (D-20261130-N97) and what we tried

Frankie restated G-reg on 2026-11-30 "for now": recovery, the residual check and the
face-displacement clause are judged on many-grain, roughly isotropic beds (here cyl_anneal0),
where R5 passes clauses 1 and 3 at both spacings; small box networks are reported but not gated.
The original G-reg may be revisited, so this is the record of what was tried:

| tried | result | why it fell short |
|---|---|---|
| R0, whole-voxel translation (2021 method) | 2-5 um, 1-3 deg | no rotation, integer shifts |
| R1, R0 plus sub-voxel refinement on trilinear label mismatch | locks onto whole voxels | trilinear mismatch is lowest at integer shifts (N94); replaced by a blurred boundary-density criterion |
| R2, R1 plus rotation (boundary density) | cylinder 0.4 deg, 0.7-1.0 um; saddle drifts 4 deg, 9 um | in-plane freedoms of a single face fixed only by its curvature |
| R3, cylinder exterior for 4 freedoms | cylinder 0.24-0.30 deg | exterior tilt noise 0.01-0.10 deg at 128 um height; exterior leaves the grid on the x2 bed |
| R4, R3 plus least squares on face displacements | cylinder 0.08-0.10 deg, 0.21 um; ties R5 on face error | rotation floor from the exterior fit |
| R5, lattice rotation + exterior axis + axial least squares | cylinder 0.010-0.014 deg, 0.19-0.21 um, face error 1.03-1.04x exact (passes) | box networks 1.7-2.3 um: the measured field's own rigid part (1.35-2.0 um truth plus up to 0.4 um mesh) cannot be separated by grain-only registration |
| residual-rigid-motion check (6-freedom chi2, block bootstrap) | passes at zero on the cylinder; misses 0.5 um (SE 0.28 um), sees 1 um in 5/8, 2 um in 8/8 | floor is the motion's own rigid scatter; falls about as 1/sqrt(faces) |

Not tried, candidates if G-reg is revisited:
- A plane-exterior arm for box beds (their walls are visible: 5-11% unlabelled voxels).
- The 3-freedom (translation) chi2 for the residual check (computed, not reported).
- A bed of Anneal0 size (about 2430 grains), where the check's predicted SE is about 0.06 um.
- A systematic lattice calibration rotation between scans (would pass straight into R5).
- The joint fit of transform and modes (after M1).
