# T3a findings: Anneal0-seeded simulator

Branch `feature/boundary-motion-t3a`. **Status: built and run; not passed as written.** Runs A
(measured orientations), B (orientations permuted, seed 51) and C (equal M and gamma) each wrote
6 states, groundtruth in the I0 format and h = 4 um virtual-experiment volumes, on the full
volume at 2 um. The stop rule did not fire.
- (t1) reported. 2,294 grains, filled fraction 3.6% of the mask. Twin faces: A 12.3% by count,
  21.9% by area; B 2.0% and 2.1%. T2 had 1.3% to 2.5% twin pairs.
- (t2) passed in part. Passed: the equal-energy junction check, volume conservation, wall fixed,
  Herring bins between 105 and 135 degrees. Failed as written:
  - low-angle class slope over assigned: 1.114 (A) and 1.130 (B), tolerance 10%
  - Herring bins at the ends: 90-105 and 135-160 degrees, worst 2.19 deg (A) and 2.58 deg (B),
    tolerance 2 deg
  - contact angles: A and B fail at state 0 only, C at states 0 and 1 (state-1 mean 1.04 deg).
    State 0: mean 1.64 to 1.74 deg against 1 deg, median |dev| 3.13 to 3.24 deg against 3 deg.
    For A and B, states 1 to 5 are within both tolerances.
- Start state: the h/4 upsampling bound holds only as a mean (0.33 um); 1.47% of the mask
  voxels move by one fine voxel (2 um, h/2).
- (t3) reported, against the half grid. On a 240 um sub-box, 2 um against 1 um gives 17% / 21%
  (displacement, intervals 1 / 2), 29% / 46% (velocity) and 18% (curvature). T2 gave 14-31% /
  29-34% / 19% at 1 um against 0.5 um. The coarse grid runs fast: +7.6% and +9.7% displacement
  bias.
- (t4) met by time, failed by memory as written. Wall time is 9.2 to 11.5 min per run, alone,
  on 6 workers. Peak memory is 7.46 GB (A), 8.15 GB (B) and 8.56 GB (C) in decimal GB (6.95,
  7.59 and 7.97 GiB). B and C exceed the 8 GB written in the gate (decimal); so does the start
  step (8.72 GB, 8.12 GiB).
- (t5) met: grains in the core (at least 20 um from the exterior) 1,410 to 264 (A), 1,300 to 251
  (B), 1,297 to 254 (C); whole mask 2,001 to 360, 1,873 to 342, 1,865 to 328.
Decisions D-20261130-N141 to N145.

## Setup

- **Mask** (`ggm.motion.t3.start`): a generalized cylinder. The axis comes from a least-squares
  fit to the lateral edge of the indexed region: radius 502.6 um, RMS 15.6 um, tilt 2.0 deg.
  The edge radius r(theta) is the median over the fitted layers per 2-degree bin, median-smoothed
  over 5 bins: 458 to 528 um, mean 504 um. Layers 22 to 45 are left out (rows Q2/Q3), and so
  are 46 and 47, flagged by the refit rule (edge RMS above 3 times the median layer RMS). Those
  layers deviate 16 to 72 um from the profile; the others 3.7 to 7.1 um. The wall is the same
  at every height. The scan's end faces are walls too, with the same neutral wetting.
- **Start labels** (4 um): indexed voxels outside the mask dropped (20,869, 0.61% of indexed).
  Unindexed voxels inside filled from the nearest grain: 125,246, 3.6% of the mask; 1.3% in the
  fitted layers, 7.5% in layers 22 to 47. Grains under 8 voxels dropped and filled (127 grains,
  457 voxels); 9 grains lie wholly outside the mask. That leaves 2,294 grains from the file's
  2,430.
- **Orientation**: each grain takes the voxel quaternion at its most interior high-confidence
  voxel measured as that grain. The median within-grain spread to it is 0.068 deg (p90 0.12);
  42 grains spread over 2 deg.
- **Fine grid**: 2 um, 160 x 528 x 538 voxels (45.5 M), 28.0 M inside the mask. The mask is
  evaluated at the fine voxel centres, so the wall is smooth and not the measured staircase.
  Smoothing is a per-grain Gaussian, sigma 2 um, argmax inside the mask. It moves 1.47% of the
  mask voxels, a mean gross boundary displacement of 0.33 um (h/4 = 1 um). Every moved voxel
  touches the original boundary, so a local move is one fine voxel (2 um, h/2). The h/4 bound
  holds as a mean, not pointwise.
- **Wall** (`ggm.motion.t2.sim`, `exterior=True`): label 0 is a fixed phase. No grain enters it
  and it is never updated. The grain-exterior energy and kernel are the same for every grain,
  so the exterior's term in phi_i is the same for every grain and cancels exactly. Leaving it
  out gives neutral wetting, 90 degrees. There are 10 voxels of exterior margin (kernel pad 9),
  so no FFT box wraps. Unit test: a 25-degree tilted boundary relaxes to under 2 deg at the
  wall, and the exterior and the volume are unchanged.
- **Properties**: `t2_property_model.json` with the T2 kernels (two Gaussians spanning M gamma
  0.36e-6 to 1.26e-6 mm^2/min, s_min 1.5 voxels, dt 12.5 min). Pair draws use seed 52 for A
  and B, over all pairs; 23,115 pairs (0.9%) are clipped. C has M gamma 1e-6 and gamma 1 for
  every pair, with the same kernels, so it differs from A and B only in the pair properties.
- **Schedule**: 4 settle steps (50 min) before state 0, then a snapshot whenever the
  area-weighted RMS face displacement reaches 4 um. The interval RMS is 3.93 to 4.08 um in every
  run. Intervals last 225 to 412 min (18 to 33 steps). Rates are centred over a window of 4
  steps.
- **Outputs** (`runs/t3a/<tag>/`): `states/t3a_<tag>_s0..s5` in the I0 format, with fine
  labels (0 = exterior), the sample-frame domain and origin (the measured file's coordinates),
  events, and the property model (null for C). `vexp/t3a_<tag>_s<k>_h4.npz` holds centre-point
  sampling on the measured 4 um grid (80 x 264 x 269), with conf 0 on the exterior. The centre
  point falls on a fine-voxel corner; the tie goes to the upper voxel (a +1e-6 h offset).
  Grain ids are start-state ids; `orig_id` in each state's notes maps them to the file.

## Start state and classes (t1, `results/t3a_start.json`)

| realization | faces | twin (count / area) | low angle | general | all pairs: twin / low angle |
|---|---|---|---|---|---|
| A, 4 um start | 12,997 | 12.3% / 21.9% | 4.6% / 5.8% | 83.1% / 72.3% | 2.1% / 3.0% |
| B, 4 um start | 12,997 | 2.0% / 2.1% | 3.0% / 2.7% | 95.0% / 95.3% | 2.1% / 3.0% |
| A, 2 um start | 13,043 | 12.3% / 21.7% | 4.6% / 5.8% | 83.1% / 72.5% | |

- Over all pairs A and B are the same, since a permutation keeps the multiset of
  misorientations. The difference lies in which grains touch: annealing twins put 6 to 10 times
  T2's twin share on the faces of A.
- Twin faces by state: A 1,346, 624, 360, 240, 172, 126; B 230, 148, 114, 79, 63, 56. For any
  twin-class statement in T3b, A is the better-populated realization.

## Physics clauses (t2, `results/t3a_gate.json`)

| clause | A | B | C | tolerance | status |
|---|---|---|---|---|---|
| equal-energy angles, sub-box, last state | | | mean 119.98, RMS 2.78 deg | 1 and 3 deg | met |
| equal-energy angles, full volume, states 3-5 | | | mean 119.99, RMS 2.19-2.62 deg | 1 and 3 deg | (C, reported) |
| class slope / assigned (twin, LA, general) | 1.067, 1.114, 1.042 | 1.085, 1.130, 1.097 | | 10% | **fails** (LA) |
| class slope / all-face slope | 1.014, 1.059, 0.991 | 0.987, 1.028, 0.999 | | reported | - |
| Herring bins, worst | 2.19 deg (135-160) | 2.58 deg (135-160) | | 2 deg | **fails** |
| Herring bins 105-135 | within 0.70 deg | within 1.12 deg | | 2 deg | - |
| volume in the mask (ledger, direct) | 0 | 0 | 0 | 1e-3 | met |
| exterior voxels changed | 0 | 0 | 0 | 0 | met |
| contact mean / median abs, state 0 | 1.64 / 3.24 deg | 1.67 / 3.13 deg | 1.74 / 3.15 deg | 1 / 3 deg | **fails** |
| contact mean / median abs, states 1-5 | 0.48-0.88 / 1.34-1.87 | 0.35-0.95 / 1.33-1.89 | 0.40-1.04 / 1.30-1.85 | 1 / 3 deg | met (C state 1 mean 1.04) |
| contact RMS, states 1-5 | 2.81-3.69 deg | 2.93-3.72 deg | 2.84-3.64 deg | reported | - |
| triangle violations | 0 | 0 | 0 | 0 | met |
| v dt / h (interval RMS) | 3.93-4.02 um | 3.93-4.03 um | 3.95-4.08 um | about 4 um | met |

- Tolerances (`TOL` in `run_t3.py`) were written in the uncommitted script before the runs; the
  script was first committed at 14:41, after all runs, and was edited at 14:19 between runs A
  and B (Herring filter, field rename). This is not verifiable from git.
- One gate change was made after the A results were visible. The Herring filter
  (`expected_hi < 160`) meant to drop the total row but also dropped the 135-160 bin. It was
  fixed to drop only the 90-160 total, as in H1's grader. Under the old filter A's worst bin was
  1.88 deg (128-135, pass) and B's 2.05 deg (90-105, fail): the fix flips A only.
- The equal-energy check is judged at the last sub-box state, while the contact clause is judged
  at every state; the PLAN left this open. The mean contact deviation is zero by construction
  (signed by label order), so the median |dev| is the part that tests something.
- The contact clause as written takes every state, so it fails on state 0 alone (50 min after
  the start). By state 1 A and B meet both parts; C's state-1 mean is 1.04 deg, just over the
  1 deg mean tolerance, so C meets it from state 2. The lateral and end walls behave alike
  (state 5 medians: A 1.56 and 1.24 deg).
- The class slopes repeat T2's pattern: all slopes run high (all-face slope 1.052 in A, 1.098 in
  B), as in T2 (1.08-1.10), from the coarse grid's fast bias. Relative to the all-face slope
  every class is within 6%. Low angle fails against assigned in both runs; general reaches
  1.097 in B. At 2 um the bias is larger than at T2's 1 um (refinement below).
- The Herring failures sit at the ends of the range, where one energy is 0.6 or 0.7 against two
  near 1 (twin or low-angle faces at a triple line). The measured angle is pulled towards 120
  degrees by 1.7 to 2.6 deg. T2 at 1 um showed at most 1.12 deg.
- Equal-energy check: sub-box with C's settings, 240 um square, full height, walls on every
  side including the cut faces. State 0 (50 min) has RMS 8.1 deg and state 1 3.5 deg, so the
  check passes on the last state (250 min) only. The full-volume C run shows the same relaxation
  (RMS 9.9, 4.4, 3.0, 2.6, 2.2, 2.3 deg). State 0 of every run carries start-state artefacts:
  measured angles, staircase and fill.
- Volume: the grain fractions sum to the mask to float precision (the written relative error is
  0.0). The states' grain tables list only grains that own at least one voxel. A grain present
  only as a second-phase fraction is left out (6 voxels of 28 M at A state 1).

## Refinement (t3, `results/t3a_refine_A.csv`)

Common start: the same measured labels on a sub-box (measured voxels z 0-70, y 147-207,
x 170-230: 240 um square, full height, walls on all sides), upsampled to 2 um and to 1 um with
the same 2 um smoothing. Settle 50 min, then two fixed intervals of 250 min, model A. Faces of
at least 64 um^2 on the 1 um grid. Velocity uses a 25 min window, on faces present through it on
both grids. Bootstrap over faces (indicative only).

| quantity | interval 1 (state 1) | interval 2 (state 2) | T2, 1 um vs 0.5 um |
|---|---|---|---|
| displacement rel. RMS | 0.172 (0.148-0.196) | 0.210 (0.178-0.243) | 0.14-0.15 (0.21-0.26 int. 2) |
| displacement RMS (um) | 0.63 of 3.64 | 0.72 of 3.41 | 0.26-0.28 of 1.8 |
| displacement rel. bias | +7.6% | +9.7% | +7.8% to +8.2% |
| velocity rel. RMS | 0.289 (0.241-0.336) | 0.465 (0.321-0.602) | 0.29-0.34 |
| curvature rel. RMS | 0.180 (0.142-0.226) | 0.182 (0.151-0.221) | 0.19 |
| area rel. RMS | 0.029 | 0.036 | 0.033-0.036 |

- Grains in the sub-box: 2 um 170, 99, 80; 1 um 174, 105, 83. Faces matched: 433 of 447 and 336
  of 350.
- This is 2 um against 1 um, not against the limit, and it mixes two things: divergence of the
  two trajectories (dominant for per-face displacement and velocity) and the error of measuring
  the truth on a 2 um grid.
- Against the limit, Richardson extrapolation gives about 2 times the 2-vs-1 error for a
  first-order scheme (34-42% displacement) and 4/3 for second order. T2 found 1 um still +8%
  fast against 0.5 um, so the bias does not halve per refinement; the 2 um fast bias against the
  limit is plausibly +15% or more.
- For mobility scoring the figure that matters is the class-mean bias, measured directly: class
  slope over assigned is 1.04 to 1.13 and differs by class and realization. Per-face errors of
  17-21% (18% curvature) cannot support a per-face 10% band; class means over hundreds of faces
  can, if scored against the simulation's own truth-fit slope.
- The interval here is longer (250 min, 3.4 to 3.6 um RMS) than T2's 100 min common-state
  interval (1.8 um). As a fraction of the interval displacement the error is close to T2's at
  1 um; in um it is 2.4 times larger.
- At state 0 (50 min after the common start) velocity already differs by 36% and curvature by
  15%.

## Cost (t4, `results/t3a_probe.json`, `t3a_<tag>_run.json`)

| run | steps | wall (min) | peak (GB, decimal) | peak (GiB) | status |
|---|---|---|---|---|---|
| probe full 2 um | 12 | 5.9 s/step | 5.90 | 5.49 | - |
| probe 1 um sub-volume, 400 um square | 8 | 6.3 s/step | 8.05 | 7.50 | - |
| A | 146 | 11.5 | 7.46 | 6.95 | met |
| B | 130 | 9.6 | 8.15 | 7.59 | **fails as written** |
| C | 129 | 9.2 | 8.56 | 7.97 | **fails as written** |
| refinement (2 um + 1 um sub-box) | 45 + 180 | 4.1 | 6.73 | 6.27 | - |
| equal-energy sub-box | 26 | 0.3 | 3.07 | 2.86 | - |
| start (tables, fine labels) | | 5.8 | 8.72 | 8.12 | - |

- Every main run ran alone on 6 workers (other users' work was on the machine, load about 2-3).
  Wall time includes the virtual experiment (50-55 s). The peak is ru_maxrss during the
  simulation, set by the snapshot measurements (two record sets at s_m 2 and 1.5 held at once)
  on top of the 8-slot fields (about 90 bytes per voxel).
- The memory overrun is 2% (B) and 7% (C) in decimal GB; both stay under 8 GiB. Cheap fixes:
  measure the s_m 1.5 records after freeing the s_m 2 ones, or use 6 slots. Neither was tried.
- **Grid choice (N141).** Both candidates fit the time limit. The 1 um sub-volume was rejected:
  its probe peak was at the limit (8.05 GB), it starts with 522 grains and is projected under
  100 by state 5 (A lost 44%, 34%, 25%, 20%, 19% per interval), and its four cut faces would
  be artificial walls. The full volume at 2 um keeps the real wall everywhere and 251 or more
  core grains, at the cost of a coarser truth (refinement above).

## Limits

- The 2 um truth carries 17-21% displacement, 29-46% velocity and 18% curvature error against
  1 um, and more against the limit. Coarse grids run 8-10% fast. Any T3b error at the 10% level
  is inside the truth's own error.
- The wall is a generalized cylinder fitted to layers outside 22-47. In layers 22-47 the mask
  includes about 7.5% of material filled from the nearest grain (the measured section there is
  narrower and noisier); those layers' boundaries near the wall are invented.
- The end faces are neutral walls; the real sample continues past them. Boundaries meet them at
  90 degrees, which the real ones need not do.
- Fill and drop: 3.6% of the mask is filled; grains under 8 voxels (R_eq under 5 um) are gone
  before state 0.
- Twins have the T2 model's energy 0.6 and mobility 0.45. Real coherent twins have far lower
  energy and barely move; this is a property-model choice, not Ni physics.
- The scheme's low-angle and twin pairs read 6-13% fast against assigned, and junction angles
  where energies differ are biased towards 120 degrees by up to 2.6 deg at 2 um.
- Curvature is NaN on 13% to 46% of faces (no interior), as in T2.
- State 0 of each run is 50 min after the measured start and still relaxing (junction and
  contact angles); T3b may want to treat interval 0-1 separately.
- Fixed in the T2 code (`sim.py`): the transfer-function cache inserted a key, cleared itself
  when it held more than 4,000 shapes, then read the key it had just cleared. That is a
  deterministic KeyError (first reached with about 2,000 grains), not a thread race. It now reads
  through a local variable. The review checked T2 bit-identity: old and new `sim.py` give
  identical states and transfers with exterior=False.
- Some labels hold twin lamellae: 4 of 60 sampled twin-face grains have over 10% of their voxels
  Sigma3-related to the reference orientation, which picks one variant.
- Hand-off to T3b: the frozen M1c and D6 scripts rebuild virtual experiments from the states
  (random placements, hard-coded T2 state names) and do not read `vexp/*.npz`. At the full
  volume (80 x 264 x 269) `direct_d1._grain_gradients` would hold a full-volume gradient per
  grain, about 136 GB at state 0. The mesher timeout (900 s) and label-0 handling inside the
  volume are untested at this size. The vexp `meta_json` origin carries the tie-break offset
  (-0.019999996 against -0.02), and there are 5 all-exterior z-layers at each end.
- The `grains_start` field written in the A and B run JSONs counted grains at the end. It was
  renamed after the runs (`grains_vol_positive_end`, plus `grains_state0`), with a note in the
  file; the script now writes `grains_state0`.

## Reproduce

```bash
uv run --group dev pytest -q tests                                          # 207 pass
uv run --group dev python scripts/boundary_motion/t3/run_t3.py start        # 6 min
uv run --group dev python scripts/boundary_motion/t3/run_t3.py probe --steps 12
uv run --group dev python scripts/boundary_motion/t3/run_t3.py probe --factor 4 --steps 8 \
    --box '[[0,70],[127,227],[150,250]]'
uv run --group dev python scripts/boundary_motion/t3/run_t3.py equal        # 20 s
uv run --group dev python scripts/boundary_motion/t3/run_t3.py refine       # 4 min
uv run --group dev python scripts/boundary_motion/t3/run_t3.py run --tag A  # 11.5 min, alone
uv run --group dev python scripts/boundary_motion/t3/run_t3.py run --tag B  # 9.6 min, alone
uv run --group dev python scripts/boundary_motion/t3/run_t3.py run --tag C  # 9.2 min, alone
uv run --group dev python scripts/boundary_motion/t3/run_t3.py gate --tags A B C
```

The probe numbers in `t3a_probe.json` came from a scratch copy of the probe logic, run before
the `probe` sub-command existed. The sub-command was smoke-tested afterwards on a small box.

## Corrections from the independent review

- Tolerances were not committed before the runs (first commit after all runs); stated as such.
- Herring: the post-run filter fix flips A only; B fails under either filter.
- Contact: C fails at states 0 and 1, not state 0 only.
- The cache fix was a deterministic KeyError, not a race; T2 bit-identity checked.
- Start-state h/4 bound holds as a mean only; the start step exceeded 8 GB.
- (t3): the 2-vs-1 numbers mix trajectory divergence and truth-measurement error; the
  class-slope bias is the figure for T3b.
- T3b cannot run the frozen pipeline unchanged on the full volume (memory in D1 gradients).
