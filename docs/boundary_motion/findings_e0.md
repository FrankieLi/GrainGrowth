# E0 findings: null pair on Anneal0 (odd against even layers)

Branch `feature/boundary-motion-e0`. **Status: stopped at step 1 by the pre-registered stop rule;
no real-data voxel was read.** The curvature map failed the held-out test in one size bin, so as
written step 2 (real data) was not run.
- (e1) met for real data: no real-data voxel was read (`runs/e0/real_start.txt` does not exist).
  Step 0 did not precede all of step 1 (review):
  - the A measurement started at 17:47:55, before the step-0 commit a84bd32 at 17:52:07;
    `frozen_config.json`, `analyse_e0.py` and `grade_e0.py` were saved again during it
    (17:48-17:51);
  - a pilot on T3a A state 1 (`timing.py`, `peek.py`, 17:42-17:46) computed Q_full, Q_null and M
    per bin before the thresholds were frozen, so the thresholds were set after an A-only look;
  - B, the held-out set, was measured only after the commit (17:58-18:07); no B statistic existed
    before it, and the test failed, so there was no favourable tuning.
  - Disclosure: at about 17:44, before step 0, the implementer opened `data/anneal0_4um.npz`
    for its array names, shapes, dtypes, spacing and origin, to plan the split. No voxel value
    was read. It left no script. (`np.load(...)["labels"].shape` loads the array; future
    peeks should read only the npy headers.)
- (e2) not met.
  - y_piece: the displacement map is established. A's map predicts B's full-resolution robust
    sd at 1.03 / 1.00 / 1.05 / 1.13 of the observed (size bins <16 / 16-64 / 64-256 / >=256
    h^2; band 0.85-1.15). Every bin is judged.
  - k^: the curvature map fails. The ratios are 1.09 / 1.06 / **1.18** (16-64 / 64-256 /
    >=256; the <16 bin has no truth-valid faces). The >=256 bin lies outside the band. Its 95%
    interval [1.10, 1.29] is post hoc (`posthoc_e0.py`; review recompute [1.09, 1.27]) and
    straddles the band edge; the rule judges point estimates, as pre-registered.
  - y_piece at >=256 is 1.13 [1.06, 1.22] (post hoc), also straddling 1.15, and M_y shows the
    same jump from A to B at >=256 (1.39 against 1.08). The displacement pass is marginal.
  - Under the config, the map has to hold for both quantities, so the stop rule fired.
- (e3) not reached: no real-data noise ratio, noise widening factor or widened bias bar.
- (e4) not reached: no outlier rule and no tier from real data.
- Post hoc diagnosis (simulation only; no grade changes):
  - The failing bin is driven by A's large twin faces. They carry an error shared by both
    halves, which the half difference cannot see: M = 1.69, against 0.92 for A general and
    1.10 for B twin.
  - Twin faces make up 17% of A's >=256 rows, against 5% of B's.
  - For general faces alone, A's map predicts B at 1.06 / 1.05 / 1.10.
  - Removing a per-bin scale (k^ against truth) does not repair it: the residual map gives
    1.16 at >=256.
- G-blind kept:
  - Real data were not touched.
  - On simulation, curvature was compared with truth curvature and displacement with truth
    displacement only. No velocity-curvature statistic, mobility or class ratio was computed.

Decisions D-20261130-N159 to N162 (N163 unused). Wall time about 36 min (17:36 to 18:12).
Measurement took 19 min on 3 workers, with peaks of 2.4 GB per process and 3.0 GB per mesher.

## Setup

- Split (`ggm.motion.e0`): the even layers (0, 2, ...) and the odd layers (1, 3, ...) of a 4 um
  volume. Each half has 8 um z spacing, and the halves are 4 um apart.
  - Each half is prepared on its own voxels: mask, nearest-grain fill with a z distance of
    2 h, and grains below 4 half voxels dropped. The full volume drops grains below 8 voxels.
  - Each half is then placed on a common grid of spacing h. Its voxel centres sit h/2 below the
    full grid and it has nz + 1 layers; measured layer l fills voxels l and l + 1.
  - So each 2 h slab is centred on the plane where it was sampled. The 4 um offset between the
    halves is modelled, not removed.
  - The frozen M1c measurement then runs unchanged at h = 4 um: rim identity on the raw split
    mesh, q-bin scale and validity, the noise model sd = c (A/h^2)^-p, and the piece ray between
    lap 0.5 h meshes.
  - The offset-ignored diagnostic (odd mesh moved by -h) was measured but is not analysed,
    because it belongs to step 2.
- Data:
  - T3a A vexp states 0-5 (the 4 um centre-sampled grid, parity 0) build the map.
  - T3a B states 0-5 are the held-out test.
  - Truth curvature uses the T3b rule (valid fraction >= 0.2, area >= 64 um^2). Truth
    displacement is T3a's interval displacement.
- Statistics, per size bin of the full-resolution rim area:
  - Spread is a robust variance, (1.4826 MAD)^2. Intervals come from a grain bootstrap with
    200 draws, as in M1c.
  - Curvature uses standardized errors: z = error / sqrt(nvar_frozen).
    - Q_full = s^2((k^_full - k_t) / sd_full).
    - Q_null = s^2((k^_odd - k^_even) / sqrt(nvar_even + nvar_odd)).
    - Map M = Q_full / Q_null.
    - z scaling Z = mean half-error variance / full-error variance.
    - Independence I = Q_null / (Q_even + Q_odd).
  - Displacement uses um:
    - d0 = null piece ray even -> odd at a state (truth 0);
    - e_full = full-resolution interval displacement - truth;
    - map M_y = s^2(e_full) / s^2(d0).
  - The test predicts B's full-resolution sd from B's own null statistic and A's M.
- Rows: A has 14,337 curvature rows, 26,827 null rows and 15,102 interval rows; B has 14,233,
  25,275 and 14,353.

## Curvature map (`results/e0_step1_map.csv`)

| | bin (h^2) | rows | Q_full | Q_null | M [95%] | Z | I | corr(e_even, e_odd) |
|---|---|---|---|---|---|---|---|---|
| A | 16-64 | 2,909 | 0.77 | 1.11 | 0.69 [0.63, 0.76] | 2.16 | 0.34 | 0.13 |
| A | 64-256 | 9,088 | 0.87 | 1.07 | 0.81 [0.78, 0.87] | 2.23 | 0.28 | 0.31 |
| A | >=256 | 2,340 | 1.00 | 0.96 | 1.04 [0.94, 1.18] | 2.10 | 0.23 | 0.57 |
| A | all | 14,337 | 0.87 | 1.05 | 0.82 [0.79, 0.87] | 2.19 | 0.28 | 0.24 |
| B | 16-64 | 2,945 | 0.68 | 1.17 | 0.59 [0.53, 0.64] | 2.33 | 0.37 | 0.02 |
| B | 64-256 | 8,916 | 0.76 | 1.05 | 0.73 [0.69, 0.77] | 2.27 | 0.31 | 0.24 |
| B | >=256 | 2,372 | 0.76 | 1.01 | 0.75 [0.67, 0.83] | 2.52 | 0.26 | 0.46 |
| B | all | 14,233 | 0.75 | 1.06 | 0.70 [0.68, 0.73] | 2.30 | 0.31 | 0.15 |

- The half difference agrees with the frozen noise model to within 4-17% (Q_null 0.96-1.17;
  intervals 0.90-1.25). Plain variances are larger: overall 1.45 for the null against 1.05
  robust, which means heavy tails.
- The full-resolution error is below the model, at 0.68-1.00 robust.
- Z, measured: a half-resolution k^ has 2.1-2.5 times the standardized error variance of the
  full resolution. Simple z-thinning would predict about 2.
- I = 0.23-0.37: the half difference carries only a quarter to a third of the half-resolution
  error. The rest is common to both halves.
- That common part grows with face size: corr(e_even, e_odd) is 0.02-0.13 at 16-64 and
  0.46-0.57 at >=256. So M rises with size, and the large-face error is mostly invisible to
  any between-halves null.
- By estimated R/h on A (<3 / 3-6 / 6-12 / >=12): M is 1.17 [0.88, 2.28] / 0.76 / 0.71 / 0.79,
  with 111 / 1,023 / 2,927 / 10,276 rows. On B it is 1.86 / 0.51 / 0.58 / 0.69.

## Displacement map

| | bin (h^2) | null rows | interval rows | sd(d0) um | sd(e_full) um | sd(e_half) um | M_y [95%] | Z | I |
|---|---|---|---|---|---|---|---|---|---|
| A | <16 | 5,703 | 1,105 | 0.85 | 0.79 | 1.26 | 0.86 [0.78, 1.00] | 2.57 | 0.45 |
| A | 16-64 | 9,585 | 4,541 | 0.36 | 0.42 | 0.65 | 1.32 [1.23, 1.42] | 2.43 | 0.31 |
| A | 64-256 | 9,192 | 7,516 | 0.18 | 0.23 | 0.33 | 1.67 [1.54, 1.76] | 2.11 | 0.28 |
| A | >=256 | 2,347 | 1,940 | 0.094 | 0.11 | 0.17 | 1.39 [1.22, 1.54] | 2.33 | 0.31 |
| B | <16 | 4,918 | 913 | 0.81 | 0.73 | 1.09 | 0.81 [0.75, 0.93] | 2.25 | 0.55 |
| B | 16-64 | 8,999 | 4,220 | 0.35 | 0.40 | 0.61 | 1.32 [1.19, 1.41] | 2.37 | 0.32 |
| B | 64-256 | 8,984 | 7,294 | 0.18 | 0.22 | 0.32 | 1.53 [1.40, 1.66] | 2.19 | 0.30 |
| B | >=256 | 2,374 | 1,926 | 0.097 | 0.10 | 0.16 | 1.08 [0.98, 1.20] | 2.48 | 0.37 |

- The null displacement has no bias: its mean is within +-0.01 um in every bin.
- The full-resolution interval error is about as wide as the null: 0.86-1.67 times its
  variance.
- Half-resolution interval errors are 2.1-2.6 times the full-resolution variance.

## Held-out prediction on B (`results/e0_step1_prediction.csv`)

| quantity | <16 | 16-64 | 64-256 | >=256 | rows judged | established |
|---|---|---|---|---|---|---|
| k^ (pred / obs sd) | no truth | 1.09 | 1.06 | **1.18** [1.10, 1.29] | 100% | no |
| y_piece (pred / obs sd) | 1.03 | 1.00 | 1.05 | 1.13 | 100% | yes |

## Post hoc diagnosis (`results/e0_posthoc_step1.csv`, `results/e0_posthoc_class.csv`)

Simulation only, written after the failure.

| | bin | twin share of rows | M twin | M low angle | M general |
|---|---|---|---|---|---|
| A | 64-256 | 13% | 1.04 | 0.75 | 0.79 |
| A | >=256 | 17% | **1.69** | 1.00 | 0.92 |
| B | 64-256 | 3% | 1.09 | 0.57 | 0.73 |
| B | >=256 | 5% | 1.10 | 0.57 | 0.76 |

- Large A twin faces have Q_full 1.64 against Q_null 0.97: an error shared by both halves.
  This is consistent with X1's twin scale term (the rim identity is calibrated on 120-degree
  junctions, and twin faces meet at other angles), but that source is not tested here.
- A carries the measured orientations (12% twin faces), and B's are permuted. So A's map
  includes a twin-composition term that B lacks, and the test penalizes the difference in
  composition.
- General faces alone, A's map applied to B: 1.06 / 1.05 / 1.10, inside the band.
- Scale is not the cause. Per bin the scale of k^ against truth is 1.01 / 1.04 / 1.06 (A) and
  0.99 / 1.02 / 1.05 (B). With the scale removed, the residual map still predicts 1.09 / 1.07 /
  1.16 [1.08, 1.24].
- Every curvature ratio is above 1: A's map overpredicts B's full-resolution k^ error in every
  bin.

## What P0 should take

- **No noise widening factor, outlier rule or tier from E0.** None was measured, because the
  real data were not read. P0 cannot cite E0 for its real-data noise. The T3b-tier bar (X1:
  -5.2%, per class -3.2 to -7.4%) stands without the real-data widening that N158 asked for.
- Simulation facts that any repeat of E0 or P0 can use (not real-data numbers):
  - The between-halves null sees only 23-37% of the half-resolution k^ error and 28-55% of
    the displacement error. A null pair underestimates the error by construction, so it needs
    a map. It cannot be used raw.
  - The k^ map depends on the face-class composition (twin faces). A map from A, which has the
    measured orientations, is the closer one for Anneal0. That is an argument, not a test.
  - The displacement map transfers between realizations. sd(d0) is 0.09-0.85 um by size bin,
    and the full-resolution sd is 0.10-0.79 um.
- Options for the loop (proposed, not taken; N162):
  - (a) E0b: re-register step 1 with the curvature map stratified by class, or restricted to
    general faces, and judged on a held-out run of the same composition. One option is a new
    T3a realization with measured orientations and a different seed. Twin faces' shared error
    would then be carried as a simulation-tier systematic.
  - (b) Run only the displacement null on real data, since its map passed. This needs a new
    decision, because the pre-registered stop covers both quantities.
  - (c) Leave E0 closed and let P0 pre-register a larger bar without a real-data noise
    measurement.

## Limits

- There is one held-out realization (B), and it shares A's start geometry. The test cannot
  separate composition from other realization differences.
- Truth curvature exists only on faces of about 30 h^2 or more, so the <16 h^2 curvature bin
  is unmapped. For displacement it is mapped.
- Rows are single states (curvature) and single intervals (displacement), not the two-state
  rows of the M1c fit. State 0 (still relaxing) is pooled with states 1-5.
- The mesher runs with seed 0, so the null holds no mesher randomness beyond the voxel content.
- Spreads are robust. Plain variances are larger: the k^ null has heavy tails, and tail rates
  were not part of step 1.

## Reproduce

```
uv run --group dev python -W ignore scripts/boundary_motion/e0/measure_e0.py --dataset A   # 10 min
uv run --group dev python -W ignore scripts/boundary_motion/e0/measure_e0.py --dataset B   # 9 min
uv run --group dev python -W ignore scripts/boundary_motion/e0/analyse_e0.py step1         # 1 min
uv run --group dev python -W ignore scripts/boundary_motion/e0/posthoc_e0.py               # post hoc
uv run --group dev python scripts/boundary_motion/e0/grade_e0.py
uv run --group dev pytest -q tests                                                         # 225 pass
```

Run directory: `runs/e0/{A,B,logs}` (not committed). Results:
`results/e0_step1_{map,prediction}.csv`, `results/e0_step1_summary.json`,
`results/e0_posthoc_{step1,class}.csv`, `results/e0_grades.json`.

## Corrections from the independent review

- Timeline: step 0 was committed after the A measurement had started and after an A-only pilot of
  the map; B was measured only after the commit. (e1) holds for real data only.
- The k^ >=256 interval [1.10, 1.29] is post hoc and straddles the band edge; y_piece at >=256 is
  1.13 [1.06, 1.22] (post hoc), a marginal pass with the same large-face jump.
- General faces only: 1.06 [0.98, 1.13] / 1.05 [1.01, 1.10] / 1.10 [1.00, 1.18]. Inside the band
  at the point estimate, but the upper bound at >=256 crosses it and a systematic 5-10% gap above
  1 remains; low-angle faces also differ (M at >=256 1.00 in A, 0.57 in B; 11% and 5% of rows).
  The twin effect explains the point failure, not the whole A-B difference.
- A common-mode k^ error (twin faces at >=256; half-error correlation 0.57) is invisible to any
  between-halves null. On real data it can only be carried over from simulation: a limitation
  of the null, not a fixable composition mismatch.
- Design defect for any rerun: the e4 outlier rule's "<= 1% beyond 4 robust sd" branch cannot be
  met on simulation; the null displacement has 3.8-5.7% (A) and 3.3-7.0% (B) beyond 4 sd.
- Step 2 on real data would need the same area floor as the truth-valid simulation rows
  (>= 64 um^2), and the unindexed-voxel fill is exercised only on real data.
