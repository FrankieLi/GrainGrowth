# H1 findings: held-out test on a new T2 realization

Branch `feature/boundary-motion-h1`. **Status: not passed as pre-registered.**
- (h1) met: the new anisotropic T2 run (base seed 41) meets every G-sim clause the scored run
  (seed 21) met. The stop rule did not fire.
- (h2) fails on one item: twin ratio +7.2% against the carried band -25% to -5%. The absolute
  values (-1.2 / -1.2 / -1.6%) and the low-angle ratio (+4.3%) are inside their bands.
- (h3) (b), (d), (f), (g) pass; (a) passes on both point values but the twin interval reaches
  +16.7%. (g) now passes (-4.4 / -2.6 / -2.0%); on the old realization it failed.
- (h4) D6 (b) median +2.6% [+1.1, +4.1]; area-weighted RMS 36.0% [11.6, 58.3], which fails
  15% under every truth operator in the sweep (37% to 45%).
Decisions D-20261130-N135 to N139. Compute: about 67 minutes of wall time on 3 cores, 30
of them two mesher timeouts.

## Setup

- Seed: the scored aniso run used base seed 21 (Voronoi 21, orientations 22, pair draws 23);
  iso used 11 to 13, refine and rim 31 to 33. H1 uses 41 (41, 42, 43).
- Model, grid (256^3 at 1 um, 800 seeds, 500 start grains), kernels and the 4 um RMS
  schedule are unchanged.
- Run: `run_t2.py aniso --aniso-seed 41 --aniso-out runs/h1/t2_aniso`. Wall time 19.9 min
  run alone (the scored run took 45.2 min alongside two other jobs); 632 steps against 667.
- Plumbing only (b69e488): `--aniso-seed` and `--aniso-out`. 3abfb28 keeps 5 traceback lines
  of a failed placement. The frozen M1c and D6 scripts and configs are unchanged; their CLIs
  already took the states directory.
- M1c: the frozen placements 11, 12, 13 with spares 14, 15. Placements 11 and 14 hit the
  900 s mesher timeout; the run uses 12, 13, 15 (tails in `h1_m1c_placements_used.json`).
- D6: the frozen placements 21, 22, 23; none failed.

## G-sim check (h1) (`results/h1_gsim.csv`)

| clause | seed 21 | seed 41 | tolerance | status |
|---|---|---|---|---|
| grains per state | 498, 302, 185, 138, 104 | 500, 318, 204, 136, 100 | 100 to 500 | met |
| class slopes / assigned | 1.086, 1.080, 1.097 | 1.091, 1.065, 1.066 | 10% | met |
| class slopes / all-face slope | 0.996, 0.991, 1.006 | 1.022, 0.998, 0.999 | 10% | met |
| angle mean, worst deviation from 120 | 0.013 deg | 0.013 deg | 1 deg | met |
| Herring network, worst bin | 1.12 deg | 0.89 deg | 2 deg | met |
| v dt / h | 1.000 to 1.004 | 0.993 to 1.001 | 0.95 to 1.05 | met |
| triangle violations | 0 | 0 | 0 | met |
| aniso MS median vs assigned mix | -3.4% [-11.6, +6.2] | -8.5% [-15.2, -1.5] | 5 points | fails |

- The MS row was added in H1. It applies the isotropic MS form with the D6 truth operator, per
  grain state at R_eq >= 5 h, against the faces' assigned area mix.
- T2 graded MacPherson-Srolovitz on the isotropic run only, so this is not a clause the
  anisotropic run passed before.
- The row was committed before its result could be seen, and it fails as written. The
  difference between the realizations has a 95% interval of -16 to +7 points (grain bootstrap,
  added after the run in 5caa1c6), which suggests the 5-point tolerance was tighter than the
  noise; that interval is post hoc and does not change the grade.
- Twin pairs are 1.3% of pairs against 2.5%. There are 136 twin faces in the read-back against
  394, and 131 M1c twin face intervals per placement against 355.

## M1c on the new states (`results/h1_m1c_t2_*`)

| arm | twin | low angle | general | ratios |
|---|---|---|---|---|
| assigned | 0.45 | 0.60 | 1.00 | 0.45, 0.60 |
| read-back truth fit, seed 41 | 0.481 | 0.641 | 1.081 | 0.444, 0.593 |
| matched-row truth, seed 41 | 0.424 | 0.550 | 0.882 | 0.481, 0.624 |
| headline, seed 41 | 0.419 | 0.544 | 0.869 | 0.483, 0.626 |
| matched-row truth, seed 21 | 0.402 | 0.564 | 0.921 | 0.436, 0.613 |
| headline, seed 21 | 0.376 | 0.573 | 0.998 | 0.377, 0.575 |

- The headline follows the new matched-row truth within 1.6% in every class. The headline arm
  against truth curvature reads +4.1 / +1.2 / +0.4%.
- The twin ratio moved from -16.3% to +7.2% of assigned between realizations. The matched-row
  truth ratio moved too, from -3.1% to +6.9%. The "twin ratio low by about 15%" carried in N128
  therefore does not hold up. That is all two draws can show: the twin error has no consistent
  sign across them and stays unresolved at about +-20%.
- Half of the old -16% came from the general class reading +8.3% high; the old twin absolute
  was only -6.4%.
- The shift between realizations (about 23 points) is roughly 3.5 times the within-realization
  95% half-width (7 to 10%). The face bootstrap understates the spread between realizations.
- The twin fraction (1.3% against 2.5% of pairs) depends on the orientation draws, so the two
  realizations differ in class composition, not only in geometry.
- Coverage 99.98% of face intervals; 4,251 rows per placement.
- Survival with bracketed timing still fails: grain term -0.1 / -17 / -39%, face term
  -100 / -96 / -29%.

## Bands from both realizations (proposed; h2 failed)

| quantity | seed 21 | seed 41 | grader (symmetric) | union of 95% intervals | proposed band |
|---|---|---|---|---|---|
| twin absolute | -6.4% | -1.2% | +-7% | -11.9 to +4.7 | +-10% (interval union about +-12%) |
| low-angle absolute | +1.6% | -1.2% | +-5% | -4.6 to +5.5 | +-10% (carried band kept as floor) |
| general absolute | +8.3% | -1.6% | +-9% | -6.1 to +13.4 | +-10% (interval union about +-13%) |
| twin ratio | -16.3% | +7.2% | +-17% | -23.6 to +16.7 | +-20%, no low bias (union about +-24%) |
| low-angle ratio | -4.2% | +4.3% | +-5% | -9.6 to +12.0 | +-10% (carried band kept as floor; union about +-12%) |

- These bands are the observed spread of two point estimates, rounded up. They are not
  coverage intervals. The interval-union column is the more cautious reading, and the shift
  between realizations exceeds the within-realization intervals.
- Band rule changed after the run. The rule committed before the run (1980758) was "every point
  estimate, rounded outward", asymmetric; it gives twin ratio [-20%, +10%], twin absolute
  [-10%, 0], general absolute [-5%, +10%]. Commit 5caa1c6, made after the run and disclosed in
  its message, replaced it with a symmetric +-max|point| rule (the grader column). The proposed
  band keeps the carried +-10% as a floor for the low-angle rows.
- Two realizations are a small sample; the twin band rests on few twin faces in each
  (131 and 355 face intervals). A later step with a different twin fraction must re-establish
  the twin band.

## D6 on the new states (`results/h1_d6_t2_*`, `h1_d6_sweep.csv`)

| truth operator | median (old) | RMS (old) | median (new) | RMS (new) |
|---|---|---|---|---|
| quad + c4 (frozen) | +1.5% | 11.4% | +2.6% | 36.0% |
| quad + c3 | +2.7% | 12.0% | +4.1% | 37.2% |
| quad + c2 | +6.1% | 13.9% | +7.9% | 39.9% |
| q2 + c4 | +7.0% | 14.5% | +8.9% | 40.0% |
| q2 + c2 | +12.4% | 18.9% | +14.6% | 45.0% |

- The median is consistent across realizations and operators (+1.5% to +15%).
- 176 rows (42 grains) pass the D rule. 86% of rows are within 15%.
- Two grains (444 and 58, interval 1, R about 22 to 24 um, small |D|) carry 88% of the squared
  error.
  - Without the three largest rows the RMS is 14.5%.
  - Per interval the RMS is 52 / 13 / 6 / 21%.
- Correction from the review: these rows have truth k = -0.012, so the truth rate runs against
  the isotropic MS drive while |D| is moderate (D0 about -0.106, 1.7 times the D-rule
  threshold). 12 new rows (grains 58, 212, 444, 523) and 14 old rows have truth k <= 0. The
  relative error has near-zero or negative denominators there, so the area-weighted relative
  RMS is ill-defined on these grains, not only noisy.
- Post hoc metric (not pre-registered): (k_est - k_true) / assigned mobility has median +1.5% on
  both realizations and RMS 10.5% (new) against 8.0% (old).
- The 176 rows are 3 placements of about 59 truth grain-intervals, so the effective sample is
  small.
- Class regression (c) is unidentified again: twin 0, low-angle ratio 1.65.

## Limits

- Two realizations of one property model, grid and schedule; the twin class is thin in both.
- The new run's final state has exactly 100 grains, at the floor of the clause.
- The D1 chain check at state 4 reads relative RMS 0.64 to 0.72 (0.25 to 0.43 in states 1 to
  3; old run 0.22 to 0.42). The review traced it to one face (254|762, 744 um^2): estimated
  -86.8 um against truth -9.8 um, 87% of the squared error. Without it the RMS is 0.91 um
  (relative about 0.23), in line with the old run; bias -2%. It looks like a D1 matching or
  periodic-wrap failure on one face. The M1c piece arm is not affected (1.0045).
- The mesher timed out on 2 of 5 M1c placements (old run: 1 of 4). M1c used its last spare;
  one more failure would have left no result.
- The mesher (`deps/`) is linked from the main checkout and has no pinned version.

## Reproduce

```bash
uv run --group dev python -W ignore scripts/boundary_motion/t2/run_t2.py aniso \
    --aniso-seed 41 --aniso-out runs/h1/t2_aniso --results runs/h1/t2_results     # 20 min
uv run --group dev python -W ignore scripts/boundary_motion/d6/truth_d6.py \
    --t2 runs/h1/t2_aniso --out runs/h1/d6/t2_truth.pkl                           # 1.2 min
uv run --group dev python -W ignore scripts/boundary_motion/m1c/measure_m1c.py \
    --t2 runs/h1/t2_aniso --out runs/h1/m1c                                       # 2-32 min
uv run --group dev python -W ignore scripts/boundary_motion/d6/measure_d6.py \
    --t2 runs/h1/t2_aniso --out runs/h1/d6                                        # 1.6 min
uv run --group dev python -W ignore scripts/boundary_motion/m1c/analyse_m1c.py \
    --t2 runs/h1/t2_aniso --meas runs/h1/m1c --prefix h1_m1c_t2                   # 4 min
D6_RES=runs/h1/d6_res uv run --group dev python -W ignore \
    scripts/boundary_motion/d6/analyse_d6.py --runs runs/h1/d6   # copied to results/h1_d6_t2_*
uv run --group dev python -W ignore scripts/boundary_motion/h1/sweep_d6_h1.py \
    --t2 runs/t2/aniso --meas runs/d6 --out runs/h1/d6_sweep --tag old            # 3 min
uv run --group dev python -W ignore scripts/boundary_motion/h1/sweep_d6_h1.py \
    --t2 runs/h1/t2_aniso --meas runs/h1/d6 --out runs/h1/d6_sweep --tag new      # 3 min
uv run --group dev python scripts/boundary_motion/h1/grade_h1.py
uv run --group dev pytest -q tests                                                # 201 pass
```

## Corrections from the independent review

- Bands: the pre-run band rule was replaced after the run; N139 now states the floor and the
  interval-union values beside the proposed bands.
- Twin: "a property of the first microstructure, not a systematic bias" replaced by "no
  consistent sign across two realizations; unresolved at about +-20%".
- D6 (h4): the dominant rows have truth k <= 0; the relative RMS is ill-defined there. The
  absolute-over-mobility metric is reported as post hoc.
- D1 state 4: one outlier face, now described in Limits.
