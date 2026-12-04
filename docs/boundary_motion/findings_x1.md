# X1 findings: where the absolute-scale bias comes from (post hoc diagnostic)

Branch `feature/boundary-motion-x1`. **Status: diagnostic complete; all four clauses met.**
- (x1) met, largely by construction: the telescoping is exact, so the 2-point clause only bounds
  the cross terms of the additive form. The checks that carry weight are the exact reproduction of
  m_ref and the headline, and the review's term-order check (refitting the curvature term on truth
  displacement moves it by at most 0.2 points). Per class the headline/read-back ratio telescopes
  exactly into row selection, truth definition, displacement and curvature model (logs add). Added
  as percentages, the terms match the observed gap within 1.2 points in every class, dataset and
  window, so the stop rule did not fire.
  - T3b main window: row selection -2.3 to +1.4%; truth definition -3.6 to -7.1%;
    displacement -1.3 to +3.0%; curvature model -1.9 to -10.1%.
- (x2) explained: the truth-definition term is time averaging (a trapezoid effect).
  - Interval truth is the time mean of the velocity over the mean of the two end curvatures.
    Read-back is the instantaneous velocity on the instantaneous curvature.
  - v(t) is convex over an interval. The trapezoid part is -7 to -10% on T3b and -10 to -18%
    on T2 and H1.
  - Rows whose end velocities differ by at least half their mean carry 89-99% of it in the
    main windows.
  - Rate-window length is not the cause: re-centring the velocity window changes the
    read-back by at most 0.12%.
  - The read-back fit itself depends on the face population. Faces gone by the next state
    read 5-15% above survivors.
- (x3) T3b: close to uniform across observable subsets with leverage (face size >= 64 h^2,
  estimated R/h, sign of the estimated curvature, wall adjacency): calibration slopes 0.90-0.97
  (A, B) and 0.96-1.00 (C). The slope b is corr(k^, k_t) / rms ratio. On T3b corr is 0.96-0.98
  and the rms ratio 1.00-1.10: in C (rms ratio 0.996-1.009) the deficit is all dilution by
  leftover uncorrelated error; in A twin (rms ratio 1.10, corr 0.973) it is mostly scale. So the
  term is part leftover noise, part scale, and the noise part will differ on real data. On T2
  and H1 the term is a cancellation between curvature-sign subsets (T2 general b 1.21 / 0.28;
  H1 general +9.0 / -10.1 points, b 1.08 / 0.09); the "smaller grain grows" subset holds about
  10% of leverage there against 0.6-1.7% on T3b. T2's near-zero common scale is cancellation,
  not accuracy.
- (x4) stated, per tier (section "Recommendation for P0"). Matched-row interval truth is the
  absolute reference; this choice was made after seeing the numbers (below).
  - T3b tier (2 um, wall; the P0-like tier): headline against matched truth -5.2% (sd 1.8;
    A -6.8, B -5.4, C -3.3; per class -3.2 to -7.4%). Every T3b per-class 95% interval lies
    below zero. C shares A's geometry: two independent class-model realizations plus a null.
  - T2/H1 tier (1 um, periodic), secondary: -0.2% (sd 1.6; T2 +1.0, H1 -1.3).
  - Against the read-back fit: -11.9% pooled (sd 3.4%).
- Post hoc only: no rescoring of T3b, no band, config or grader edit, no simulation, no
  re-measurement. No displacement estimators are ranked by a velocity-curvature statistic.

Decisions D-20261130-N153 to N156. Wall time about 15 min; the diagnostic runs in 6 s on
5 workers.

## Method

- Inputs, all existing:
  - the frozen M1c analyses (`analysis.pkl`) of T2 (`runs/m1c`), H1 (`runs/h1/m1c`) and T3b
    A, B, C, main and start windows (`runs/t3b/<tag>/m1c_<window>`);
  - the face arrays of the groundtruth states those analyses used;
  - T3a fine labels, only for wall adjacency (T3b's rule `t3b.exterior_grains`, which also
    counts the box faces).
- Telescoping per class:

  m_H / m_TF = (m_RR / m_TF) (m_M / m_RR) (m_Hx / m_M) (m_H / m_Hx)

  | ratio | term | definition |
  |---|---|---|
  | m_RR / m_TF | row selection | m_TF: read-back truth-fit (T3b: graded truth_fit; T2, H1: M1c's m_rb). m_RR: the same definition on the estimator's rows and weights, both ends pooled |
  | m_M / m_RR | truth definition | m_M: matched-row truth, interval displacement / dt on the mean end curvature (M1c m_ref) |
  | m_Hx / m_M | displacement | m_Hx: headline displacement arm (mesh piece ray) on truth curvature, OLS |
  | m_H / m_Hx | curvature model | m_H: headline, `rc_hom_broad` on the calibrated rim |

  The truth term splits at m_VM, the mean of the two end velocities on the mean curvature:
  - curvature averaging and end pooling, m_VM / m_RR;
  - the trapezoid, m_M / m_VM.
- Checks: m_M reproduces m_ref and the headline refit reproduces the stored headline, both
  exactly. Recomputed read-back fits equal m_rb and the graded truth_fit. Equality at both area
  cuts (4 and 64 um^2) is vacuous: no curvature-valid face is below 64 um^2 (minimum valid area
  132 um^2 on T2 s1, 504 um^2 on A s2).
- Intervals: grain bootstrap with the M1c seeds ([77, b]), so the stored headline and
  diagnostic draws (100) are paired with recomputed truth draws.
  - Row selection: grains of rows and truth faces are resampled together (seeds [78, b]).
  - Placement spread: every term per placement, with the headline refitted per placement.
- Curvature model. At the `rc_hom` optimum, m_c = sum om y k^ / sum om k^2, with
  om = w (1 - background responsibility).
  - So m_H / m_Hom - 1 splits exactly over rows, where m_Hom is the slope on truth curvature
    with the same weights.
  - The calibration slope b_S = sum_S om k_t k^ / sum_S om k^2 tests E[k_t | k^] = k^ on
    subsets defined by observables.
  - Subsets defined by truth curvature regress to the mean. They are reported but not used
    for localization.

## Decomposition, main windows (`results/x1_decomposition.csv`)

Percent; class order twin / low angle / general.

| | total | row | truth | (trapezoid) | disp | curvature | residual |
|---|---|---|---|---|---|---|---|
| T2 | -22.4 / -12.0 / -9.4 | -1.3 / +0.3 / -1.2 | -16.0 / -13.7 / -15.3 | -14.7 / -14.7 / -17.1 | +2.8 / +0.7 / +0.3 | -9.0 / +0.9 / +8.0 | +1.1 / -0.2 / -1.2 |
| H1 | -12.8 / -15.2 / -19.7 | -1.6 / -0.4 / -2.2 | -10.4 / -13.8 / -16.5 | -10.3 / -17.0 / -18.0 | +4.1 / +1.2 / +0.3 | -5.1 / -2.3 / -1.9 | +0.1 / +0.2 / +0.7 |
| A | -11.0 / -11.5 / -11.3 | +0.5 / -2.3 / -1.1 | -4.4 / -3.7 / -3.6 | -9.9 / -7.0 / -7.0 | +3.0 / +0.8 / -0.3 | -10.1 / -6.7 / -6.8 | -0.0 / +0.4 / +0.4 |
| B | -9.5 / -11.5 / -8.3 | -0.6 / +1.4 / +1.3 | -3.8 / -7.1 / -4.8 | -6.7 / -8.7 / -8.8 | +1.5 / +0.8 / -0.5 | -6.7 / -6.8 / -4.3 | +0.2 / +0.2 / +0.1 |
| C | -8.4 / -8.9 / -6.2 | +1.1 / +1.1 / +0.5 | -6.1 / -7.0 / -3.6 | -9.5 / -6.8 / -7.8 | -0.5 / -1.3 / -0.5 | -3.0 / -1.9 / -2.8 | +0.1 / +0.1 / +0.1 |

95% intervals (grain bootstrap, 100 paired draws):

| | total | curvature |
|---|---|---|
| A | [-13.2, -8.8] / [-13.7, -9.1] / [-12.1, -10.5] | [-11.9, -8.3] / [-8.4, -5.1] / [-7.6, -6.0] |
| B | [-12.3, -5.4] / [-15.3, -7.1] / [-9.5, -7.4] | [-9.7, -2.5] / [-8.7, -5.0] / [-5.0, -3.7] |
| C | [-11.3, -5.2] / [-11.6, -7.0] / [-6.8, -5.4] | [-4.2, -1.6] / [-3.3, -0.4] / [-3.3, -2.3] |

Truth-term intervals:
- T3b: inside [-11.2, -1.5];
- T2: [-19.9, -12.1] (twin) to [-18.8, -13.4] (general).

Spread over placements (three parities of one 4 um grid, a lower bound):

| term | T3b | T2 | H1 |
|---|---|---|---|
| total | 0.2-1.9 points | up to 3.9 | 5-13 |
| curvature | 0-2.6 | | 6-16 |
| row, truth | within 0.8 | | |

Start window, states 0-1 (reported; truth term -2.4 to -8.9%):

| | total | truth | disp | curvature |
|---|---|---|---|---|
| A | -6.6 / -6.6 / -10.7 | -2.5 / -5.8 / -3.6 | +7.8 / +2.7 / +1.2 | -10.8 / -6.7 / -6.7 |
| B | -5.0 / -2.2 / -5.7 | -4.0 / -2.4 / -5.3 | +5.1 / +5.5 / +1.8 | -5.5 / -5.3 / -3.7 |
| C | -8.5 / -8.9 / -4.3 | -6.8 / -8.9 / -6.1 | +1.9 / +2.9 / +1.3 | -4.8 / -6.1 / -1.7 |

What the table shows:
- The review's split holds in sign and order.
  - Row selection: -2.3 to +1.4% on T3b, -2.2 to +0.3% on T2 and H1.
  - Truth definition: -3.6 to -7.1% on T3b (review: 4-6%).
  - Curvature model: -1.9 to -10.1% on T3b (review: 3-7%).
- New: the displacement arm.
  - It reads +3.0% (A twin) and +1.5% (B twin), and up to +7.8% in the A start window.
  - It partly offsets the curvature term on twins. So the review's curvature figure, taken
    against matched rows with displacement included, understated the twin term.
- The truth term is 2-3 times larger on T2 and H1 than on T3b, at similar dt (275-503 min).
  - The trapezoid itself is smaller on T3b: -7 to -10%, against -10 to -18%.
  - Curvature averaging adds -0.2 to +6.2% on T3b, and -1.5 to +3.9% on T2 and H1.

## Truth definition (`results/x1_truth*.csv`)

| | end-0 slope (gen.) | end-1 slope (gen.) | end1/end0 per interval | trapezoid | rate-window effect | window |
|---|---|---|---|---|---|---|
| T2 | 0.920 | 1.134 | +5 to +30% | -14.7 / -14.7 / -17.1 | <= 0.01% | 12.5 min |
| H1 | 0.917 | 1.097 | 0 to +22% | -10.3 / -17.0 / -18.0 | <= 0.01% | 12.5 min |
| A | 0.965 | 1.055 | +5 to +13% | -9.9 / -7.0 / -7.0 | 0.06-0.08% | 50 min |
| B | 1.039 | 1.137 | -1 to +22% | -6.7 / -8.7 / -8.8 | 0.08-0.11% | 50 min |
| C | 1.063 | 1.136 | +5 to +14% | -9.5 / -6.8 / -7.8 | 0.08-0.12% | 50 min |

- Trapezoid.
  - If v = m kappa holds at each instant, d/dt = m <kappa>_t. The mean of the two end
    curvatures exceeds <kappa>_t when kappa(t) is convex, so matched truth reads below m.
  - The mean of the end velocities exceeds |d/dt| on 56-58% of the area. The median excess is
    2% on T3b and 5-6% on T2 and H1.
  - Split by the relative change |v1 - v0| / |v_end| (`x1_truth_trapezoid.csv`):
    - below 0.25: trapezoid within -2.4%;
    - 0.5 to 1: -7 to -14%;
    - above 1: -21 to -38%.
  - Rows with a change of at least 0.5 carry 89-95% of the term on T3b main (40-49% of rows)
    and 94-99% on T2 and H1 (61-72% of rows).
- Rate window.
  - A quadratic v(t) through v0, v1 and d/dt gives v'' per row. A centred window W reads
    v + v'' W^2 / 12.
  - Removing that changes the read-back slope by at most 0.12% (T3b, W = 50 min) and 0.01%
    (T2 and H1, W = 12.5 min as recorded in the state notes).
  - W^2 / (2 dt^2) is 0.01 or less of the trapezoid.
- End 0 against end 1 at the same state.
  - The estimator's rows used as end 0 (faces surviving the next interval) read 3-18% below
    the full state. Rows used as end 1 read -1 to +7% around it.
  - All faces of a state (`x1_truth_fate.csv`): faces absent at the next state read 5-15%
    above faces present. General class: A 1.09-1.13 against 0.99-1.00; T2 1.08-1.14 against
    0.97-1.05.
  - So read-back depends on the face population. It is also why read-back sits 3-13% above
    assigned on T3b, while matched truth is within -2 to +7% of assigned (`x1_bias_bar.csv`).
- Not settled: whether the fast-dying excess is curvature under-measurement on small faces or
  real kinetics.

## Curvature model (`results/x1_curvature.csv`)

m_H / m_Hx split into substitution (k^ for truth) and weighting (background responsibility);
calibration slope b on observable subsets.

| | substitution | weighting | b by estimated R/h (<6 / 6-12 / >=12) | b by size (16-64 / 64-256 / >=256 h^2) |
|---|---|---|---|---|
| A twin | -9.4 | -0.8 | 0.68-0.91 / 0.93 / 0.91 | 0.64 / 0.91 / 0.91 |
| A general | -5.6 | -1.0 | 0.89 / 0.96 / 0.93 | 0.85 / 0.96 / 0.95 |
| B general | -2.8 | -1.1 | 0.93 / 0.97 / 0.96 | 0.86 / 0.98 / 0.97 |
| C general | -0.8 | -1.2 | 0.97 / 1.00 / 0.97 | 0.88 / 1.00 / 0.97 |
| T2 general | +9.8 | -1.6 | 1.08 / 1.15 / 1.10 | 1.14 / 1.07 / - |
| H1 general | -1.1 | -0.8 | 0.80 / 0.97 / 1.00 | 1.00 / 1.03 / - |

- T3b: the shortfall is spread across observable subsets.
  - In each estimated-R/h bin and sign bin the share follows the bin's leverage, with b
    0.90-0.97 (A, B) and 0.96-1.00 (C).
  - The rms ratio of k^ to k_t is 1.00-1.10. The de-attenuated rim is slightly too large
    across the board, more so in A (classes, twin-rich) than in C (same start geometry,
    equal M).
  - Small faces (16-64 h^2) have b mostly 0.75-0.88 (A twin 0.64, C low angle 1.01). They
    carry 3-15% of the leverage.
- Wall adjacency (T3a, `exterior_grains`, which includes the box faces).
  - 83-92% of rows are wall-adjacent; they carry 87-94% of the leverage and 54-100% of the
    shortfall.
  - Non-wall rows have b 0.82-1.02. The shortfall is not a wall effect.
- T2: the term changes sign by class. In the general class, rows whose estimated curvature
  says the larger grain grows have b = 1.21 (share +18.9 points). The rest have b = 0.28
  (share -9.1). On T2 the term is a cancellation between subsets; on T3b it is a common scale.

## Recommendation for P0

- Absolute reference: **matched-row interval truth**, as in M1c and H1. **This choice is post
  hoc**: it was made after seeing that the headline reads about -3% against it and -12% against
  read-back. The reasons are defensible (it was N139's original reference, and the estimator's
  target is the interval quantity: interval displacement / dt on the two-state curvature), but
  T3b's verdict is unchanged: its absolutes falling inside +-10% against matched truth is not a
  pass. P0 should pre-register matched truth as primary, with read-back and assigned always
  reported beside it.
- Neither reference equals the assigned M. Read-back sits +3 to +13% above assigned on T3b and
  +7 to +10% on T2/H1 (population-dependent, see Truth definition). Matched truth is -2 to +7%
  of assigned on T3b but -6 to -12% on T2/H1. The -4 to -17% between them is the "interval
  against read-back" gap, not an interval-to-instantaneous offset. An absolute M gamma from P0
  carries both offsets.
- Headline against assigned (twin / low angle / general): T2 -16.4 / -4.5 / -0.2%, H1 -6.9 /
  -9.3 / -13.1%, A -6.3 / -1.4 / -8.4%, B -5.4 / -2.5 / -0.1% (from findings_m1c, findings_h1,
  findings_t3b; C has no class assignment).
- **Common-scale bias bar** of the headline against matched-row truth (class mean of logs, main
  windows; `results/x1_summary.json`), stated per tier:

  | tier | realizations | mean | sd | per class |
  |---|---|---|---|---|
  | T3b (2 um, wall; primary for P0) | A -6.8, B -5.4, C -3.3 | **-5.2%** | 1.8 | -3.2 to -7.4% |
  | T2/H1 (1 um, periodic; secondary) | T2 +1.0, H1 -1.3 | -0.2% | 1.6 | T2 general +8.3% is a cancellation |
  | pooled (for reference only) | all five | -3.2% | 3.1 | |

  - Against the read-back law: -14.8 / -15.9 / -11.3 / -9.7 / -7.8, mean -11.9% (sd 3.4%).
- P0 should state absolute class mobilities as interval mobilities against matched-row truth,
  with the T3b-tier bar (about -5% +- 2%, per class to -7.4%), widened if E0 finds real-data
  noise above the simulation's (the dilution part of the curvature term scales with noise).
  Class ratios stay the primary claim: they held within 0.2-3.5% on T3b.

## Limits

- Post hoc on one estimator configuration. The bias bar rests on five realizations:
  - two at 1 um fine (T2, H1);
  - three at 2 um on the Anneal0 start (A, B, C). C shares A's geometry and is a null, not an
    independent class-model realization.
- Placements are parities of one 4 um grid, so their spread is a lower bound. The bootstrap
  is over grains and conditional on the placements.
- The trapezoid explanation rests on two things: its localization to rows with large
  velocity change, and the per-row v'' it implies. It is not tested against velocity
  integrated within intervals, which needs denser snapshots (a re-simulation).
- The fast-dying-face excess in read-back is measured, not explained.
- The curvature-model reading (a multiplicative over-estimate) fits the evidence. Its source
  (rim scale, M1b q-bin scales or noise model at T3a geometry) is not separated.
- T2 and H1 read-back fits use states 0-4; T3b uses the window's states. Both are as
  originally graded or reported.

## Reproduce

```
uv run --group dev python -W ignore scripts/boundary_motion/x1/diagnose_x1.py --workers 5
uv run --group dev python scripts/boundary_motion/x1/tables_x1.py
```

Per-dataset detail: `runs/x1/x1_<dataset>.json` (not committed). Slim tables:
`results/x1_{decomposition,truth,truth_trapezoid,truth_fate,curvature,bias_bar}.csv` and
`results/x1_summary.json`.

## Corrections from the independent review

- The bias bar is stated per tier: T3b -5.2% (sd 1.8) is primary for P0; T2/H1 -0.2% (sd 1.6)
  secondary. The pooled sd was mostly the gap between tiers. The +-8.5% per-class envelope is
  dropped (its +8.3% end is T2's cancellation).
- The "interval-to-instantaneous offset" is renamed the interval against read-back gap; neither
  reference equals assigned M; headline against assigned is listed.
- The choice of matched-row truth is labelled post hoc; T3b's verdict is unchanged.
- Curvature model: part leftover noise (dilution, all of C's deficit), part scale (A twin); the
  T2 cancellation also occurs on H1.
- Wall adjacency: "non-wall" means interior grains only (exterior_grains includes the box faces),
  9-13% of leverage, 38-145 rows per placement for twin and low angle, no intervals. Non-wall b
  is mostly lower (0.82-0.96), so "not a wall effect" holds, but "54-100% of the shortfall"
  follows leverage; the cylinder wall and box truncation cannot be separated.
- (x1) is exact by construction; the weight-bearing checks are named.
- Trapezoid: the per-row v'' is inferred from the vbar-vend gap, so the 0.12% rate-window bound
  holds under the quadratic model (near-vanishing faces have larger v'' at end 1). Model-free
  support: the window is centred (`t2/run.py::_finish`), disp is the exact time integral of the
  same flux, and the longer T3b window (50 min) shows a smaller trapezoid than T2/H1 (12.5 min).
  The convexity is of |v| (sign-aligned).
- The area-cut equality is vacuous (no valid face below 64 um^2).
- Population effect, general class, faces gone by the next state: A 7-14% of faces, 25-39% of
  leverage, median |curvature| 3-4x the survivors; T2 33-49% of faces, 65-82% of leverage. The
  matched-row reference is effectively a survivor population, as it will be on real data.
