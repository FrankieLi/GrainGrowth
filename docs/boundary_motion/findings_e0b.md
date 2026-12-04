# E0b findings: null pair with a class-stratified map (E0 repeated)

Branch `feature/boundary-motion-e0b`. **Status: stopped at step 1 by the pre-registered stop
rule; no real-data voxel was read.** The A2 hold-out passes the pooled k^ mixture and the
y_piece map, but the per-class k^ judge fails in two of six judged cells, so step 2 was not run.
- (e1) met. Step 0 (config, `ggm.motion.e0b`, analysis, grader, measurement wrapper, A2 run
  option) was committed in 745ffc8 at 18:32:31. `runs/e0b/start.txt` reads 18:32:38, the A2
  T3a run started at 18:32:45 and the A2 E0 measurement at 18:46:12. No step-0 file was
  committed again. `runs/e0b/real_start.txt` does not exist.
  - Before the commit only E0's A outputs were read: a smoke run of the analysis with A
    standing in for A2 and for the real data (scratch output), which also gave the power check
    below. No A2 or real-data number existed before the commit.
  - `start.txt` was first written in the same second as the commit (18:32:31), which the
    grader's strict "before" would fail; it was rewritten 7 s later, before anything ran.
- (e2) not met.
  - k^ pooled mixture: passes. Predicted / observed sd on A2 is 1.02 / 1.02 / 0.94 (bins
    16-64 / 64-256 / >=256 h^2), upper bounds 1.08 / 1.07 / 1.02. The <16 bin has no
    truth-valid rows.
  - y_piece: passes. 1.07 / 0.95 / 1.00 / 1.08 (bins <16 / 16-64 / 64-256 / >=256), upper
    bounds 1.18 / 1.00 / 1.05 / 1.18.
  - k^ per class: **fails** in two of six judged cells.
    - Twin >=256: point **0.846** [0.74, 1.05], just under 0.85. M_twin is 1.69 in A and 2.36
      in A2.
    - Low angle 64-256: point 1.09 inside the band, but the upper bound **1.34** exceeds 1.25.
      The power check had passed this cell narrowly (self upper bound 1.245).
    - The other four judged cells pass: general 1.01 / 1.00 / 0.99 and twin 64-256 1.10
      (upper 1.24). Three cells are reported, not judged, because they were unpowered on A:
      twin 16-64, low angle 16-64 and low angle >=256.
  - Under the config both maps have to pass, so the stop rule fired. E0 is closed and P0
    pre-registers a wider bar without a real-data noise term (option c).
- (e3) not reached: no real-data noise ratio, widening factor or widened bias bar.
- (e4) not reached: no real-data outlier rate or tier. The recalibrated reference from
  simulation is stated below.
- G-blind kept: real data were not touched. On simulation, curvature was compared only with
  truth curvature and displacement only with truth displacement.

Decisions D-20261130-N165 to N168 (N169 unused). Wall time about 40 min (18:22 to 19:02). The A2
simulation took 12.4 min alone (peak 7.57 GB) and its E0 measurement 9.8 min on 3 workers
(peaks 2.7 GB per process, 3.3 GB per mesher). The judge took under 1 min.

## Setup

- A2 (`run_t3.py run --tag A2 --start runs/t3a --runs runs/e0b/t3a_A2`):
  - measured orientations (`quats_A`), pair-draw seed 71 (`pair_tables`);
  - otherwise identical to A: the same start labels, 2 um grid, kernels, 4 settle steps, 4 um
    snapshot schedule, 6 states and 4 um centre-sampled vexp;
  - 148 steps, interval RMS 3.97-4.04 um, 23,220 pairs clipped (A 23,115);
  - the T3a memory fix was not applied, since no test of it was run.
- Same composition as A. Twin faces by state: A2 1,349 / 624 / 344 / 247 / 173 / 128, A
  1,346 / 624 / 360 / 240 / 172 / 126. The twin share of the >=256 curvature rows is 17% in
  both.
- Measurement: E0's (`ggm.motion.e0`, the functions of `measure_e0.py`) unchanged, through
  `measure_e0b.py`. A is E0's A measurement, reused.
- Area floor: every row (A and A2) needs a measured full-resolution rim area of at least
  64 um^2 (4 h^2). It removed 1,235 null and 224 interval rows from E0's A. The curvature rows
  already met it through the truth rule.
- Classes: the T3a face class of the state (pair-table class from measured misorientation).
- Map (`ggm.motion.e0b`):
  - M_k(c, b) = Q_full / Q_null per class and size bin on A. A cell under 100 A rows takes the
    pooled M of its bin; in practice every cell had at least 131 rows.
  - The pooled mixture on A2 is sqrt(sum_c w_c M_k(c, b) Q_null,A2(c, b) / sum_c w_c
    Q_full,A2(c, b)), with w_c A2's face shares.
  - Per class: sqrt(M_k,A(c, b) Q_null,A2(c, b) / Q_full,A2(c, b)).
  - y_piece is pooled, as in E0.
- Judge: the point estimate must lie in 0.85-1.15 and the upper bound (97.5th percentile of
  200 grain-bootstrap draws, with A and A2 drawn independently) must be under 1.25.
  - A per-class cell is judged only with at least 100 rows in A and in A2 and if it is powered.
    Powered means that A against itself (independent draws of the same rows) gives an upper
    bound under 1.25.
  - This power rule is an addition to PLAN's per-class gate that loosens it (fewer judged cells),
    written into step 0 from A alone before any A2 number. With the 100-row floor as the only gate,
    a perfect map would fail the upper-bound clause on small cells by sampling alone (self upper
    bounds 1.25-1.35 for cells of 131-264 rows).
- Rows (A / A2): curvature 14,337 / 14,252; null 25,592 / 25,454; interval 14,878 / 14,833.

## k^ map on A2 (`results/e0b_step1_curvature.csv`, `e0b_step1_per_class.csv`)

| bin (h^2) | rows A / A2 | mixture [95%] | unstratified [95%] | judged | pass |
|---|---|---|---|---|---|
| 16-64 | 2,909 / 2,860 | 1.02 [0.94, 1.08] | 1.01 [0.94, 1.09] | yes | yes |
| 64-256 | 9,088 / 8,989 | 1.02 [0.99, 1.07] | 1.02 [0.99, 1.06] | yes | yes |
| >=256 | 2,340 / 2,403 | 0.94 [0.88, 1.02] | 0.99 [0.92, 1.07] | yes | yes |

| bin | class | rows A / A2 | self upper (A) | M A | M A2 | ratio [95%] | judged | pass |
|---|---|---|---|---|---|---|---|---|
| 16-64 | twin | 264 / 244 | 1.25 | 0.98 | 0.91 | 1.04 [0.77, 1.27] | no (unpowered) | - |
| 16-64 | low angle | 131 / 126 | 1.35 | 0.73 | 0.68 | 1.04 [0.79, 1.32] | no (unpowered) | - |
| 16-64 | general | 2,514 / 2,490 | 1.07 | 0.67 | 0.66 | 1.01 [0.94, 1.09] | yes | yes |
| 64-256 | twin | 1,137 / 1,145 | 1.10 | 1.04 | 0.86 | 1.10 [0.99, 1.24] | yes | yes |
| 64-256 | low angle | 581 / 571 | 1.245 | 0.75 | 0.64 | 1.09 [0.91, **1.34**] | yes | **no** |
| 64-256 | general | 7,370 / 7,273 | 1.05 | 0.79 | 0.80 | 1.00 [0.96, 1.04] | yes | yes |
| >=256 | twin | 389 / 400 | 1.23 | 1.69 | 2.36 | **0.85** [0.74, 1.05] | yes | **no** |
| >=256 | low angle | 255 / 252 | 1.27 | 1.00 | 1.09 | 0.96 [0.78, 1.24] | no (unpowered) | - |
| >=256 | general | 1,696 / 1,751 | 1.08 | 0.92 | 0.94 | 0.99 [0.89, 1.07] | yes | yes |

- General faces transfer cleanly (0.99-1.01). The 5-10% gap above 1 that E0 saw for general
  faces on B does not appear with a same-composition hold-out.
- The failing twin cell fails because A2's large twin faces carry more common-mode error than
  A's: Q_full is 1.64 (A) against 2.00 (A2), while Q_null is 0.98 against 0.85. The pooled
  mixture absorbs it (0.94), because twin faces are 17% of the bin.
- Low angle 64-256 fails on the width of its interval; its point estimate is inside the band.
  Its Q_null differs between A and A2 (1.24 against 1.44).

## Displacement map on A2 (`results/e0b_step1_displacement.csv`)

| bin (h^2) | interval rows A / A2 | M_y A | M_y A2 | sd(d0) A2 um | sd(e_full) A2 um | ratio [95%] | pass |
|---|---|---|---|---|---|---|---|
| <16 (4-16) | 881 / 880 | 0.98 | 0.86 | 0.72 | 0.67 | 1.07 [0.97, 1.18] | yes |
| 16-64 | 4,541 / 4,605 | 1.32 | 1.45 | 0.35 | 0.42 | 0.95 [0.90, 1.00] | yes |
| 64-256 | 7,516 / 7,366 | 1.67 | 1.66 | 0.18 | 0.23 | 1.00 [0.96, 1.05] | yes |
| >=256 | 1,940 / 1,982 | 1.39 | 1.20 | 0.10 | 0.11 | 1.08 [0.99, 1.18] | yes |

- Null displacement bias on A2: +0.002 to +0.015 um by bin.
- The >=256 jump in M_y that E0 saw from A to B (1.39 against 1.08) is smaller from A to A2
  (1.39 against 1.20). Every point estimate passes, but the upper bounds reach 1.18.

## Twin common-mode systematic and tails (`results/e0b_step1_twin.csv`, `step1.json`)

| bin (h^2) | M_twin A | M_twin A2 | excess over general A / A2 | A2 / A [95%] | u |
|---|---|---|---|---|---|
| 16-64 | 0.98 | 0.91 | 1.46 / 1.38 | 0.92 [0.62, 1.68] | 0.68 |
| 64-256 | 1.04 | 0.86 | 1.31 / 1.08 | 0.83 [0.65, 1.02] | 0.35 |
| >=256 | 1.69 | 2.36 | 1.84 / 2.51 | 1.40 [0.90, 1.83] | 0.83 |

- The twin common-mode error depends on the realization, not only on composition. At >=256 h^2 the
  large-face twin noise variance relative to the null is known only to within a factor of about 1.8
  (u = 0.83; the measured A2/A interval is [0.90, 1.83], symmetric only by construction of the
  envelope).
- Null displacement tails beyond 4 robust sd (median and MAD per size bin, floor applied): 4.3%
  in A and 4.3% in A2; beyond 3 sd 6.9% and 6.8%; beyond 6 sd 1.9% and 1.9%. The recalibrated
  outlier reference is therefore 4.3%, with threshold 1.5 x 4.33% = 6.5%. It was not applied,
  because no real data were read.

## What P0 should take

- **No real-data noise widening factor, outlier rate or tier from E0b**, since no real data
  were read. As PLAN E0b states for a step-1 failure, E0 is closed and P0 pre-registers a wider
  bar without a real-data noise term (option c).
- Simulation facts P0 can cite (not real-data numbers):
  - General faces: the between-halves null maps to the full-resolution k^ error, and the map
    transfers within 1% between same-composition realizations (M_general 0.67 / 0.79 / 0.92
    in A).
  - The pooled k^ map transfers within 6% when composition matches (mixture 0.94-1.02,
    unstratified 0.99-1.02). The y_piece map transfers within 8% (0.95-1.08).
  - Twin faces at >=256 h^2 have E = M_twin / M_general (a ratio of full-error-to-null variance
    ratios) of 1.8-2.5 relative to the null, varying by 40% between realizations. A P0 bar that
    does not model this should give the twin class an extra simulation-tier systematic of that size
    (u about 0.35-0.83 on the noise variance, by size bin).
  - Null displacement has heavy tails: 4.3% beyond 4 robust sd on simulation. Any outlier rule
    P0 adopts must be calibrated against that, not against a Gaussian tail.

## Limits

- A2 shares A's start geometry, orientations and grain ids, and differs only in the pair
  property draws. It is a hold-out for property draws and trajectory, not an independent
  microstructure.
- Per-class cells have 250-1,150 rows, where the upper-bound clause is close to its power
  limit: the low angle 64-256 cell was powered at 1.245 against 1.25. The power check used A
  against itself, which approximates, but does not equal, A against A2.
- The power rule (judge a cell only if it is powered) was added to step 0 after an A-only self
  comparison. It changed which cells are judged, not the thresholds. Under the 100-row rule
  alone three more cells would have been judged; twin 16-64 (upper 1.27) and low angle 16-64
  (upper 1.32) would also fail, so the outcome is the same.
- As in E0, rows are single states (curvature) and single intervals (displacement), states
  0-5 are pooled, and the mesher runs with seed 0.

## Reproduce

```
uv run --group dev python scripts/boundary_motion/t3/run_t3.py run --tag A2 --start runs/t3a \
    --runs runs/e0b/t3a_A2 --results runs/e0b/t3a_A2/results              # 12.4 min, alone
uv run --group dev python -W ignore scripts/boundary_motion/e0b/measure_e0b.py --dataset A2  # 10 min
uv run --group dev python -W ignore scripts/boundary_motion/e0b/analyse_e0b.py step1         # 1 min
uv run --group dev python scripts/boundary_motion/e0b/grade_e0b.py
uv run --group dev pytest -q tests                                                          # 231 pass
```

Run directory: `runs/e0b/{t3a_A2,A2,logs}`, `runs/e0b/{start.txt,step1.json}` (not committed).
Results: `results/e0b_step1_{curvature,per_class,displacement,twin,cells}.csv`,
`results/e0b_grades.json`, `results/e0b_t3a_A2_{run.json,states.csv}`.

## Corrections from the independent review

- The power rule is an addition to PLAN's gate that loosens it, set from A alone before any A2
  number. It does not change the outcome under the frozen seeds.
- The powered status of the failing cells depends on the bootstrap seed: self upper bounds over
  four seed pairs are 1.20-1.27 (low angle 64-256) and 1.16-1.25 (twin >=256). Under one pair
  (7/8) neither failing cell would be judged and step 1 would likely pass. The fail stands under
  the frozen seeds, but it is at the judge's resolution limit, not evidence that the stratified
  map is wrong. The twin >=256 point (0.846, 0.004 under the edge, interval containing 1) does
  not depend on the seed.
- Outlier threshold 1.5 x 4.33% = 6.5% (not 6.4%).
- The twin "1.8-2.5" figure is E = M_twin / M_general, a ratio of variance ratios.
- The mixture bootstrap holds A2's face shares fixed. A2's run.json lacks pair_seed (it is in the
  state notes).
- An honest alternative to closing E0 outright: on a same-composition hold-out the pooled k^ and
  y_piece maps passed with margin (upper bounds <= 1.18), and the real data have A's composition.
  P0 could pre-register a pooled-only real-data null read, used only to widen the bar, with the
  owner's sign-off.
- The large-face y_piece M_y jump recurs (A 1.39, A2 1.20, B 1.08); P0 should carry a 10-15%
  systematic on large-face displacement noise.
