# M1c findings: fit model, piece rule and survival timing

Branch `feature/boundary-motion-m1c`. **Status: not passed as pre-registered.**
- Pass: (b) -6.4 / +1.6 / +8.3% against the matched-row truth; (c) 99.94% of face intervals
  (general 99.997% by area) carry the rim curvature; (d) 5% outliers move the ratios by
  -0.67 / -0.48%; (f) the M1c piece rule reads 1.003 against truth displacement on T2.
- Fail: (a) twin -16.3% [-23.6, -9.2] (low angle -4.2% [-9.6, +2.9] passes); (g) truth
  displacement through the chosen model reads -8.0 / +1.4 / +8.1%; (e) no survival term within
  15% (grain term -24 / -33 / -35%, face term -98 / -117 / -30%).
Decisions D-20261130-N123 to N127. Run: about 35 minutes on 3 cores (15 of them a mesher hang).

## Corrections from the independent review

The review confirmed the blind order (84b8dd9 changes no design value; the smoke test ran on
placements already used for design) and every number, and added these points:
- **Design and scored rows are the same faces.** T2 placements are sub-voxel shifts of one
  periodic microstructure, so placements 6, 8, 9 (design) and 12, 13, 14 (scored) share every
  face, truth velocity, truth curvature and the reference (matched truth 0.4014 / 0.5642 /
  0.9235 against 0.4016 / 0.5643 / 0.9211). Only voxelization noise is independent, and it alone
  moved (g) general from -3.2% to +8.1%. With displacement at 1.003, (b) is close to the (g)
  quantity that was minimised on the design rows: (b) passes on its wording but is not
  independent of the selection, and the 6.5% vs 9.1% selection margin is within noise.
- **The chosen model was added during the design pass.** rc_het_broad, rc_hom_broad (chosen)
  and the 3 p99(|y|)^2 background floor were added after the first four candidates were scored
  on the M1b T2 truth rows (the factor 3 matches the clause-d outlier spread). The design script
  docstring is corrected.
- **The chosen model is the least robust to a wrong noise model.** On the T1g surrogate
  (where the rim error is 1.3 to 3.5 times the model) rc_hom_broad reads 0.234 of truth (-77%);
  the free-background variants hold 0.87 to 1.0.
- **The T1v surrogate passed every candidate** (-2% to -5%), so the stop rule gated nothing.
- **Twin ratio decomposition.** Matched truth 0.436 (-3.1%); headline arm against truth
  curvature 0.447 (-0.6%); the same model fed truth displacement 0.371 (-17.5%). About 14 of the
  16 points come from the curvature model (twin -8%, general +8%).
- **Piece rule.** The two PLAN-named checks pass (T1g single piece 1.006, fast T1v 0.993); the
  two extra subsets (1.021, 1.023) match D1's own bed floor (1.027, 1.021).
- **Survival.** The face-term midpoint reads -12% for general (twin and low angle about -100%);
  the bracket likelihood offered in PLAN was not tried; the linear-radius face model is
  unvalidated.
- On the scored rows the no-background variant (-6.5 / +0.1 / +5.5%) beats the chosen model on
  general, more evidence that the floor tuning did not carry over.

![M1c](results/m1c_t2.png)

Panels, left to right:
- Candidates fed truth displacement (circles: M1b T2 rows by class; squares: T1v surrogate).
- Class M gamma per arm on the scored placements relative to the matched-row truth.
- Class ratios per interval and pooled (bands: clause a).

## Blind design

- Code, design tables and `scripts/boundary_motion/m1c/frozen_config.json` were committed in
  de84895 (11:06:30). The T2 measurement started at 11:07:15, after 84b8dd9 (bootstrap workers
  did not see the config; found by a smoke test on placements 6, 8, 9 after the freeze; no
  design number changed). One scored analysis at 11:24-11:27.
- Placement 11 hit the mesher timeout (900 s) and was replaced by spare 14 by the frozen rule;
  the run uses 12, 13 and 14.
- Design inputs: exact beds (T0 calibration of M1b, T1v, T1g re-measured with the new piece
  rule) and truth displacement through candidate fits on the M1b T2 rows (6, 8, 9) with the rim
  and the frozen noise model as the only curvature input.
- Deviation 1 (N123): T1v velocities are imposed (corr with truth curvature 0.02; T1g 0.003), so
  (g) on T1v has no M gamma to recover. The T1v gate and the stop rule used a law-following
  surrogate on T1v's real rim errors (truth curvature, 25% scatter, mean of 20 draws).
- Deviation 2 (N124): no candidate met (g) on the M1b T2 rows; the frozen rule took the one with
  the smallest largest error there. The design pass also changed the surrogate from one draw to
  20 and the displacement headline rule to a mean deviation (a one-draw tie and a 0.0001 slope
  tie); both before the freeze.

## Fit model (`m1c_design_fits.csv`)

Truth displacement through each candidate on the M1b T2 rows, relative to the matched truth:

| candidate | twin | low angle | general | T1v surrogate |
|---|---|---|---|---|
| rc_het (de-attenuation, het mode, free background) | +0.8 | +7.3 | +14.0 | -2.3 |
| rc_hom (homoscedastic mode, free background) | -4.5 | +3.2 | +9.1 | -2.6 |
| rc_het_broad | -1.9 | +6.4 | +9.4 | -3.4 |
| **rc_hom_broad (chosen)** | -6.5 | +1.5 | -3.2 | -4.8 |
| eiv_size (rim, size-dependent prior) | +4.3 | +12.6 | +25.3 | -3.5 |
| eiv_size_fixtau | +3.2 | +12.2 | +24.3 | -2.0 |
| M1b mixture-EIV, four indicators (beside) | +13.0 | +13.7 | +25.9 | |
| de-attenuation, OLS, no background (beside) | -7.2 | -0.1 | -10.4 | -4.9 |

- **Diagnosis.** The size-independent prior is not the cause: a size-dependent prior or the
  noise held at the exact-bed model leaves the EIV at +24 to +25% (general). The free
  background, centred at zero velocity, models faces that barely move and takes them out;
  flooring its variance at 3 p99(|y|)^2 (gross outliers only) removes about 12% of the general
  excess. A mode variance carrying the de-attenuation uncertainty adds 5-10% more.
- **Sensitivity.** General faces are mostly 8-32 h^2, where the rim is noise dominated; the
  consecutive-state error correlation (0.27 on T1v, 0.40 on T1g) moves general by about 5%.
- **Noise model.** On T1v it holds (0.97-1.19 of the predicted error); on T1g the rim error is
  1.3-3.5 times the model, so T1g says nothing about the T2 noise.
- D3 and taubin are measured but not in the fit (not re-calibrated).

## Class mobilities on T2 (`m1c_t2_fits.csv`)

| arm | twin | low angle | general | ratios |
|---|---|---|---|---|
| assigned | 0.45 | 0.60 | 1.00 | 0.45, 0.60 |
| T2 read-back truth fit | 0.485 | 0.652 | 1.101 | 0.440, 0.592 |
| matched-row truth (area weights) | 0.402 | 0.564 | 0.921 | 0.436, 0.613 |
| headline: rc_hom_broad, piece ray | 0.376 | 0.573 | 0.998 | 0.377, 0.575 |
| truth displacement, same model (g) | 0.370 | 0.572 | 0.996 | |
| D1 l1local, same model | 0.378 | 0.574 | 1.046 | |
| rc_hom (free background) | 0.381 | 0.587 | 1.063 | |
| EIV rim, size prior | 0.412 | 0.628 | 1.151 | |
| M1b mixture-EIV (4 indicators) | 0.459 | 0.646 | 1.153 | |
| headline arm vs truth curvature (diagnostic) | 0.413 | 0.568 | 0.924 | |

- The headline arm against truth curvature reads +2.8 / +0.7 / +0.3%: the displacement is right;
  the remaining error is the curvature model (g).
- Count weights: -4.1 / 0.0 / +11.0%; no background -6.5 / +0.1 / +5.5%.
- Per interval, twin ratios 0.385 / 0.392 / 0.382 / 0.360, low angle 0.545 / 0.557 / 0.609 /
  0.613; general against its matched truth +10.7 / +13.7 / -0.9 / +6.9%.
- Bootstrap: 200 draws over grains, no draw failed; 20 draws refitted from the default start
  change by at most 8e-5.

## Displacement on T2 (`m1c_t2_displacement.csv`, standing rule)

| subset | rows / placement | piece M1c | 3 h cap | no rule | D1 |
|---|---|---|---|---|---|
| all | 4,096 | 1.003 | 0.930 | 0.895 | 1.069 |
| fast, 3 h or more | 136 | 1.004 | 0.781 | 0.885 | 1.270 |
| wrap-around | 1,053 | 1.015 | 0.934 | 0.592 | 1.057 |
| one side single, other several | 372 | 1.001 | 0.893 | 0.013 | 1.087 |
| single piece both sides | 3,043 | 0.999 | 0.929 | 1.004 | 1.074 |

- No piece-arm row is off by more than 3 h (M1b: 290 rows); 18 rows per placement lose their value
  to the guard or to an unmatched piece.
- On the exact beds the rule reads 0.993 (T1v fast), 1.006 (T1g single piece), 1.021 (T1g
  wrap-around, D1 1.027) and 1.023 on 39 T1g one-side rows (M1b code 0.948); not inside
  0.98-1.02 everywhere, so `piece_rule_verified` is false, and it was kept as headline (mean
  deviation 0.014 against D1 0.018).

## Survival (`m1c_t2_survival.csv`)

- Vanishing is observed from the measured volumes and the life is bracketed in (t_k-1, t_k]
  (self-similar extrapolation from the previous interval, clipped to [0.05 dt, dt]).
- **Grain term:** -24 / -33 / -35% (midpoint -25 / -25 / -28%); 391 vanishing grains per
  placement. The extrapolated life is 1.55 times the truth (median): grains speed up before they
  vanish, so the previous interval's rate is too slow. M1b with the truth time read +25 / +12 /
  +14%.
- **Face term** (v = d1 / t_life, which corrects the factor 9 in the M1 term): -98 / -117 / -30%
  (midpoint -92 / -115 / -12%) on 349 faces per placement. No face-level term works.

## Limits

- The matched-row truth is the reference; it reads 0.436 / 0.613 as ratios (twin -3% already).
- The design chose among candidates on T2 truth rows from placements of the same states that are
  scored; the scored (g) error (8.0%) is above the design value (6.5%).
- The rim scale is from 120-degree beds; the de-attenuation depends on the T1v rho.

## Reproduce

```bash
uv run --group dev python -W ignore scripts/boundary_motion/m1c/measure_beds_m1c.py      # 1 min
uv run --group dev python -W ignore scripts/boundary_motion/m1c/design_m1c.py --freeze   # 3 min
uv run --group dev python -W ignore scripts/boundary_motion/m1c/measure_m1c.py           # 4-18 min
uv run --group dev python -W ignore scripts/boundary_motion/m1c/analyse_m1c.py           # 3 min
uv run --group dev python scripts/boundary_motion/m1c/plot_m1c.py
uv run --group dev pytest -q tests                                                       # 192 pass
```
