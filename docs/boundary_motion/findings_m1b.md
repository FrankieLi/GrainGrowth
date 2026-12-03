# M1b findings: curvature scale, coverage and survival for mobility recovery

Branch `feature/boundary-motion-m1b`. **Status: not passed as pre-registered.**
- Pass: (c) coverage (99.96% of face intervals carry a usable curvature, general 99.999% by
  area) and (d) injected outliers (5.0% of rows per placement move the ratios by +0.14% and
  -0.02%).
- Mixed: (a) the low-angle ratio passes (-7.0% [-9.8, -4.1]); twin fails on the point estimate
  (-11.3% [-14.8, -7.2]), its interval inside 15%. (e) the grain survival term reads +6.6%
  (general) and +8.8% (low angle) against the truth on the same faces; twin +22.8% fails.
- Fail: (b) +16 / +16 / +26% against the matched-row truth fit (-4 / 0 / +6% against T2's
  read-back fit). The piece-rule mesh displacement reads 0.83 of truth on T2 (0.50 on
  wrap-around faces) although it passed on T1v and T1g (f).
Decisions D-20261130-N117 to N121. Run: about 45 minutes on 3 cores.

![M1b](results/m1b_t2.png)

Panels, left to right:
- Rim identity against the true face-mean curvature on the exact beds.
- Class M gamma per arm relative to the matched-row truth (grey band: clause b).
- Class ratios per interval and pooled (bands: clause a).

## Blind design

- Code, exact-bed calibration and `scripts/boundary_motion/m1b/frozen_config.json` were
  committed in ab4c0d7 (09:48:23) before T2 was touched; the T2 measurement started at
  09:48:28 and the scored analysis ran after it.
- One deviation, decided before any fit: the mesher timed out (900 s) on a placement-7
  state, so placement 7 was replaced by 9 (10 was measured as a spare, not used;
  `run_config.json`). No design number changed after the freeze; no post-hoc arm was run.

## Calibration on exact beds (`m1b_calib_*.csv`)

- Beds: T0 caps on a plane (90-degree and shallow rims), T0 double bubbles (three spherical
  caps at 120 degrees, exact), T1v driven cluster, T1g. h = 4 um, random sub-voxel shifts.
- **Rim identity.** The face-mean curvature is the rim conormal integral projected on the
  area vector: exact on spherical caps, zero on planes, sign of N23 checked (sphere of grain
  i reads -2 / R). It needs no ball free of a third grain.
  - On 120-degree faces it reads 0.99-1.01 below 16 h^2 and 1.05-1.11 above.
  - It depends on q = |a| / A: 1.16 / 1.09 / 1.02 / 0.91 for q in 0.15-0.3 / 0.3-0.5 /
    0.5-0.8 / above 0.8. Faces with q below 0.15 (nearly closed) are not used.
  - It fails on the caps' shallow non-equilibrium rims (1.4 to 4.2 on small faces). The
    frozen scale is from the 120-degree beds, because T2 junctions are near equilibrium.
- **D3** reads 0.95-1.02 where it has a value on exact caps and bubbles, but it has no value
  below 32 h^2 (1.5 h) or 64 h^2 (2 h). On T1v it reads 0.77-0.95: it samples face
  interiors, while the truth is the whole-face mean.
- **Mesh taubin interior** reads 1.32 / 1.17 / 1.03 from small to large faces.
- **Noise model.** Error falls as A^-p with p = 0.71 (rim), 0.77 / 0.62 (D3), 1.04 (taubin).
- **MS grain integral.** It reads 1.052 on double bubbles and 1.056 on T1v grains off the
  walls.
- **Piece rule.** Rays are rejected when they reach an unmatched piece (mutual area-share
  matching). Slope 0.993 on fast T1v faces and 1.018 on T1g wrap-around faces (no rule:
  1.135; D1 1.027); the rule was adopted as the headline arm.

## Class mobilities on T2 (`m1b_t2_fits.csv`)

| arm | twin | low angle | general | ratios |
|---|---|---|---|---|
| assigned | 0.45 | 0.60 | 1.00 | 0.45, 0.60 |
| T2 read-back truth fit | 0.485 | 0.652 | 1.101 | 0.440, 0.592 |
| matched-row truth (area weights) | 0.401 | 0.564 | 0.924 | 0.435, 0.611 |
| headline: mesh piece ray, mixture + EIV (4 indicators) | 0.466 | 0.652 | 1.168 | 0.399, 0.558 |
| D1 l1local, same model | 0.452 | 0.622 | 1.192 | 0.379, 0.522 |
| mesh 3 h cap (M1 arm) | 0.441 | 0.634 | 1.096 | 0.402, 0.578 |
| truth displacement, same model | 0.454 | 0.642 | 1.162 | 0.390, 0.552 |
| no EIV (OLS on the calibrated rim) | 0.331 | 0.372 | 0.303 | |
| EIV without background | 0.692 | 1.298 | 2.504 | |
| M1 design on its own rows (D3 2 h reference) | 0.465 | 0.635 | 1.111 | 0.419, 0.572 |

- **The latent curvature is consistent.** Free loadings of D3 1.5 h, D3 2 h and taubin
  against the calibrated rim are 0.997, 0.995 and 0.973.
- **The excess over the matched truth is in the reference, not the estimators.** Truth
  displacement through the same model reproduces the headline. The matched-row truth regresses
  interval displacement on the mean of the end-state curvatures, and it reads 16% below
  T2's own read-back fit on the general class. On T1v that pairing was already a poor stand-in
  for the interval mean (M1). (b) is not a sharp test with that reference.
- **Weights.** Count weights move the class values by -2.0 / -1.8 / +0.8%.
- Bootstrap: 200 draws over grains of the fitted rows; no draw failed.
- **Per interval.** Twin ratios are 0.42 / 0.40 / 0.38 / 0.42 and low-angle 0.55 / 0.54 /
  0.58 / 0.58; general falls from 1.20 to 1.05.

## Displacement on T2 (`m1b_t2_displacement.csv`, standing rule)

- Piece rule 0.83 [0.77, 0.88] (RMS 9.7 um), 0.50 on wrap-around faces.
- 3 h cap 0.93; D1 1.07, and 1.26 on faces moving 3 h or more. No arm sits in 0.98-1.02.
- **The exact-bed pass did not transfer.** Mutual piece matching mispairs pieces on T2's
  many small wrap-around faces. The mixture's background absorbs most of these rows, so the
  class values hardly move. They must not be used to rank the arms.

## Survival (`m1b_t2_survival.csv`)

- **Grain term.** It uses a rate of 1.5 V(k-1) / t_life and the MS curvature integral from
  the mesh at k-1. 220 of 389 vanishing grains per placement are usable (no wall contact).
  Against the truth on the same faces: +22.8 / +8.8 / +6.6%; uncensored: -15 / -17 / -40%.
- **The constant-rate face term fails** (-80 to -93%) on faces that vanish while both grains
  survive. d1 / (3 t_life) is far below the truth there.

## Limits

- The rim scale is calibrated on 120-degree beds; it is wrong on non-equilibrium rims.
- The matched-row truth and T2's read-back fit disagree by 16% on the general class.
- Twin rows are few among the short-lived faces (69 per placement).

## Reproduce

```bash
uv run --group dev python -W ignore scripts/boundary_motion/m1b/calibrate_m1b.py       # 1.6 min
uv run --group dev python -W ignore scripts/boundary_motion/m1b/calib_analyse_m1b.py --freeze
uv run --group dev python -W ignore scripts/boundary_motion/m1b/measure_m1b.py \
    --config scripts/boundary_motion/m1b/run_config.json                               # 15 min
uv run --group dev python -W ignore scripts/boundary_motion/m1b/analyse_m1b.py \
    --config scripts/boundary_motion/m1b/run_config.json                               # 20 min
uv run --group dev python scripts/boundary_motion/m1b/plot_m1b.py
uv run --group dev pytest -q tests                                                     # 184 pass
```
