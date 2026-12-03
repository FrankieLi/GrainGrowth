# D6 findings: grain-level MacPherson-Srolovitz mobility

Branch `feature/boundary-motion-d6`. **Status: not passed as pre-registered.**
- Pass after a validation-informed rule change: (a) L and E within 3% on exact shapes (worst
  cell 1.3% and 2.5%; under the first, median scale no E candidate passed). Not established:
  (b) per-grain
  effective M gamma against the same grains' truth MS fit: median +1.5% [-0.0, +4.0],
  area-weighted RMS 11.4% [7.8, 15.7] (221 grain intervals, 47 grains).
- Fail: (c) composition regression ratios 0.676 / 0.915 (assigned 0.45 / 0.60); general
  0.716, -35% against T2's read-back fit (twin and low angle within 0.4%).
- Reported: (d) vanishing grains; bracketed life too long for small grains.
Decisions D-20261130-N129 to N133. Run: about 4 minutes of compute in total on 3 cores.

## Corrections from the independent review

The review confirmed the blind order (analysis, estimators and config byte-identical to the
freeze commit) and the MS convention and sign, and corrected these readings (scratch scripts
`d6_altb.py` and reruns `d6_res{A-D}`, not committed):
- **(a).** Under the first scale rule (median ratio) E c2 read 3.1% on validation and every E
  candidate failed (c3 3.6%, mesh 3.4%, c4 10%), so the stop rule would have stopped D6 before
  T2. PLAN named no scale rule and the scales were fitted on calibration placements only, but
  (a) is a pass after a validation-informed rule change, marginal at 2.5% against 3%.
- **(b) is not established.** The D rule (fixed before the freeze, not in PLAN) drops 58% of
  rows and filters on the estimate's D too, which correlates with error. Alternatives: both
  sides at 0.05 / 0.1 / 0.2: median +1.3 / +1.5 / +4.4%, RMS 13.9 / 11.4 / 6.3%; truth only at
  0.1 / 0.05: +2.4 / +1.9%, RMS 12.2 / 15.6%; rule-free per-grain pooled fit: +1.2%, RMS 35%.
  Other truth operators validated to 1.8% on exact beds move the result: quad + c3 +2.7% /
  12.0%, quad + c2 +6.1% / 13.9%, q2 + c4 +7.0% / 14.5%, q2 + c2 +12.4% / 18.9% (fails). The
  bootstrap upper bound of the RMS is 15.7%. The median is consistent (+0.3% to +12%); the RMS
  is not established at the reference's precision.
- **Why the reference is weak.** On T2, pi E / 3 and 2 pi L nearly cancel: D is 2% to 8% of
  2 pi L for grains above 20 um, so a 1% error in L or E is a 10% to 50% error in D. The E
  estimate and the E truth share the tangent-projected plaquette count (cells 2 at 4 um, 4 at
  1 um), which allows common-mode cancellation; L (mesh vs voxel) and V are independent.
- **(c), third cause.** Besides the composition method and 72 grains, the isotropic MS form is
  misspecified on anisotropic T2 (Young angles not 120 degrees; effective k 13-14% below the
  assigned area mix). Truth-input ratios swing from 0.80 / 1.08 to 2.15 / 2.32 across truth
  operators, so the regression is unidentified. The twin and low-angle agreement carries no
  information: the twin bootstrap interval is 0 to 1.17.
- **(d).** The vanishing truth is the instantaneous rate at k-1 and the estimates are averaged
  over the life, so part of the oracle overshoot is that mismatch plus acceleration. The life =
  dt lower bound holds below 3 h only (60% of grains at 3-5 h, 21% at 5 h or more). 19 grains of
  5 h or more vanishing within one interval may be tracking or label effects.
- **Placement 23.** A genuine, reproducible mesher crash: xdm_mesh exited non-zero after
  "features protection has reached maximal number of loops" (rerun, 47 s); `measure_d6.py`
  logged only the last line.

![D6](results/d6_t2.png)

Panels, left to right:
- Selected L (blue) and E (red) on the validation beds, by R_eq / h bin (grey band: 3%).
- Per-grain effective M gamma, estimate against the truth MS fit (grey band: 15%).
- Class mobilities per arm.

## Method

- Per grain, dV/dt = -M gamma (2 pi L - pi E / 3), with kappa = k1 + k2 (N23). L = 4 R for
  a sphere in this convention; it is T2's `ms_terms` and the M1b grain term.
- D = 2 pi L - pi E / 3. The effective M gamma over an interval is
  k = -(V_k - V_k-1) / dt / ((D_k-1 + D_k) / 2) (trapezoid form).
- V is the voxel count. Arms are in `python/ggm/motion/d6.py`:
  - voxel 2 pi L: smoothed indicator, coarea total mean curvature at several s; fits lin12,
    q2 and quad;
  - voxel E: the tangent-projected triple-line count with cells of 2, 3, 4 or 6 voxels;
  - mesh 2 pi L and E: `m1.geom.grain_integrals`.
- Class mobilities: rate_i = sum_c f_ic D_i m_c, with f the l1local face-area fraction per
  class. Non-negative least squares, Huber loss (IRLS), rows divided by the grain area.

## Blind design

- Code, the exact-bed tables and `scripts/boundary_motion/d6/frozen_config.json` were
  committed in 2d5a2ab (12:00:33). The T2 measurement started at 12:00:40.
- T2 truth was computed after the freeze. One scored analysis ran at 12:04:53, with the
  scripts as frozen.
- Placement 23 failed in the mesher after 51 s and was replaced by spare 24 under the frozen
  rule; the run uses 21, 22 and 24.
- Exact beds at h = 4 um, all with closed-form L and E:
  - spheres;
  - caps (grain 1, rim angle not 120 degrees);
  - double bubbles (grains 1 and 2);
  - Kelvin cells (BCC Voronoi, randomly rotated);
  - T1g grains, E only (copy-resolved labels on 1.5 periods, walls not wrapped).
- R/h runs from 3 to 22. Placements 0 and 1 calibrate; placements 2 and 3 validate (a).
- Candidates, all pre-registered: L lin12, q2, quad, mesh; E c2, c3, c4, c6, mesh. Each gets
  one scale; the selection takes the smallest worst cell.
- Deviation, before the freeze: the first calibration pass used the median ratio as the
  scale. With it, E c2 read 3.1% low on the validation caps at R_eq/h 5-6.5 (6 grains).
  - The rule was changed to a minimax scale, which matches the worst-cell selection rule.
  - So (a) passes after a rule change that was informed by the validation split, at the
    0.6% level. The median-scale numbers are kept in `d6_beds_select.csv`.
- A periodic one-period T1g variant read E 6-11% high. The exact GBPD source is not
  periodic outside the box under a sub-voxel shift; this was confirmed by the fine-label E
  matching the polylines to 0.1-0.4%, so the variant was dropped as a sampling artefact.
- The D rule for (b) is a pre-registered population rule, not in PLAN: |D_trap| >= 0.1 x
  8 pi R_eq on both the estimate and the truth. Without it, a grain near zero driving has
  an undefined k.

## Calibration (`d6_beds.csv`, `d6_beds_select.csv`)

| candidate | scale | worst cell, calibration | worst cell, validation |
|---|---|---|---|
| L mesh (selected) | 1.0631 | 1.2% | 1.3% |
| L q2 / quad / lin12 | 0.986 / 1.003 / 1.059 | 2.7 / 3.3 / 4.8% | 2.8 / 3.5 / 5.0% |
| E c2 (selected) | 1.0115 | 1.3% | 2.5% |
| E c3 / c4 / c6 / mesh | 0.975 / 0.932 / 0.800 / 1.091 | 4.5 / 9.4 / 27 / 3.2% | 4.6 / 9.4 / 62 / 3.2% |

- The raw mesh L reads 1.04 to 1.08 on every bed, a uniform bias.
- Voxel q2 is exact on smooth bodies but -4% on Kelvin edges. quad has a 6% spread at
  R_eq/h 5.
- Larger E cells cancel the tangent on curved lines (bubble rings). c2 is the only cell size
  that holds on both curved and straight lines.
- D on validation double bubbles (R_eq/h >= 5): 0.992 of truth (sd 0.006; M1b mesh MS
  integral 1.052 before scaling).
- Truth operator on T2 fine labels (unscaled voxel arm, R_eq/h >= 13): quad (worst 1.3%)
  and E c4 (worst 0.7%).

## Per-grain effective M gamma on T2 (`d6_t2_grains.csv`)

- 522 grain intervals of grains at least 5 h in radius, off the walls and not vanishing; 72
  grains. Of these, 221 rows (47 grains, median R 28 um) pass the D rule.
- Clause (b): median +1.5%, area-weighted RMS 11.4% (95%: 7.8 to 15.7%); 91% of rows within
  15%. Per interval the medians are +3.7 / +2.7 / +2.7 / -2.0% and the RMS 7.9 / 17.5 /
  11.1 / 7.2%.
- Without the D rule: median +0.3%, RMS 208% (near-zero D).
- Interval form against the instantaneous form on truth (T2 volume rates): median -0.25%,
  IQR -9.0 to +7.8%. The trapezoid form costs no bias.
- The isotropic MS form on anisotropic T2 reads below the faces' assigned area-mix M gamma:
  truth -14% (median, IQR -48 to +20%), estimate -12%.
- Companions (other frozen candidates, same scales; `d6_t2_companions.csv`):
  - quad + mesh E: +1.2% / 14.7%; quad + c2: -3.1% / 15.1%;
  - q2 + c2: -15% / 23%; mesh + mesh: +9.4% / 21%;
  - c4 and c6 combinations: -28 to -74%.
  The exact-bed selection carried over; the per-grain result is sensitive to the E arm.

## Class mobilities (`d6_t2_fits.csv`)

| arm | twin | low angle | general | ratios |
|---|---|---|---|---|
| assigned | 0.45 | 0.60 | 1.00 | 0.45, 0.60 |
| T2 read-back truth fit | 0.485 | 0.652 | 1.101 | 0.440, 0.592 |
| M1c matched-row truth | 0.402 | 0.564 | 0.921 | 0.436, 0.613 |
| M1c headline | 0.376 | 0.573 | 0.998 | 0.377, 0.575 |
| D6 truth inputs, same regression | 0.530 | 0.717 | 0.664 | 0.80, 1.08 |
| D6 headline | 0.484 | 0.655 | 0.716 | 0.676, 0.915 |

- Bootstrap 95% intervals are wide: twin 0 to 1.17, low angle 0.27 to 1.07, general 0.45 to
  1.06; the ratio intervals span 0 to 2.5.
- Per interval the fits swing from 0 to 2.4. The pre-registered companion fit on the
  D-rule rows only gives 0.417 / 0.565 / 0.838 (ratios 0.50 / 0.67).
- Why (c) fails: 72 grains, a mostly general mix per grain, and the area-mixing
  approximation. Truth inputs through the same regression also miss (ratios +78% and +80%),
  so the failure is in the composition method, not the L or E estimate.
  - Against the truth-input fit, D6 is within 9% for every class.
  - The twin and low-angle absolute values match the read-back fit only by chance.

## Vanishing grains (`d6_t2_vanish.csv`)

- 812 vanishing grains, 801 of them with D > 0 at k-1.
- k = 1.5 V / (t_life D), with the life bracketed in the interval (extrapolated, midpoint or
  dt). The truth reference is the instantaneous rate at k-1. Error of the median:

| R at k-1 | n | extrapolated | midpoint | dt (lower bound) | truth above the bound | oracle life (diagnostic) |
|---|---|---|---|---|---|---|
| < 2 h | 136 | -67% | -83% | -92% | 100% | +9% |
| 2-3 h | 237 | -34% | -39% | -70% | 95% | +27% |
| 3-5 h | 407 | +14% | +77% | -12% | 60% | +50% |
| >= 5 h | 19 | +36% | +171% | +36% | 21% | +71% |

- The extrapolated life is 3.9 / 2.0 / 1.3 times the true life: grains speed up before they
  vanish, as in M1c.
- Even with the oracle life, the self-similar term overshoots by 9-71%. D at k-1 for these
  small grains, and the D ~ V^(1/3) assumption, do not hold near vanishing.
- The lower bound (life = dt) holds for 95-100% of grains below 3 h.

## Limits

- **Shared microstructure.** T2 placements 21, 22, 24 are sub-voxel shifts of the same five
  T2 states; earlier steps used placements of the same states. Only the voxelization noise is
  independent. D6 used no T2 data in its design, but the 47 graded grains are one
  realization.
- The truth reference is the voxel operator on 1 um labels (validated to 1.3% on exact
  shapes at R_eq/h >= 13), not T2's own fraction-field MS terms. Vanishing-grain truth at
  small R is less accurate.
- The isotropic MS form ignores anisotropic Young angles. The "effective M gamma" is a
  definition, about 13% below the faces' area-mix assignment.
- The (a) scale rule was changed once before the freeze (see Blind design).
- The mesher crashed reproducibly on placement 23 (corrections above).

## Reproduce

```bash
uv run --group dev python -W ignore scripts/boundary_motion/d6/beds_d6.py              # 3.3 min
uv run --group dev python -W ignore scripts/boundary_motion/d6/design_d6.py --freeze
uv run --group dev python -W ignore scripts/boundary_motion/d6/measure_d6.py           # 3 min
uv run --group dev python -W ignore scripts/boundary_motion/d6/truth_d6.py             # 1.2 min
uv run --group dev python -W ignore scripts/boundary_motion/d6/analyse_d6.py
uv run --group dev python scripts/boundary_motion/d6/plot_d6.py
uv run --group dev pytest -q tests                                                     # 201 pass
```
