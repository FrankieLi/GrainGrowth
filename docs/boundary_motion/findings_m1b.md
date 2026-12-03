# M1b findings: curvature scale, coverage and survival for mobility recovery

Branch `feature/boundary-motion-m1b`. **Status: not passed as pre-registered.**
- Pass: (c) coverage (99.96% of face intervals carry a usable curvature, general 99.999% by
  area) and (d) injected outliers (5.0% of rows per placement move the ratios by +0.14% and
  -0.02%).
- Fail: (a) the low-angle ratio passes (-7.0% [-9.8, -4.1]); twin fails on the point estimate
  (-11.3% [-14.8, -7.2]), its interval inside 15%. (e) fails: on strictly paired rows the grain
  survival term reads +25.5 / +11.6 / +13.7% (twin / low angle / general), and faces that vanish
  while both grains survive have no working term.
- Fail: (b) +16 / +16 / +26% against the matched-row truth fit (-4 / 0 / +6% against T2's
  read-back fit). The piece-rule mesh displacement reads 0.83 of truth on T2 (0.50 on
  wrap-around faces) although it passed on T1v and T1g (f).
Decisions D-20261130-N117 to N121. Run: about 45 minutes on 3 cores.

## Corrections from the independent review

The review confirmed the blind order (frozen config ab4c0d7 at 09:48:23, T2 measurement from
09:48:28, one scored analysis at 10:29; run_config differs only by the placement swap) and the
pre-registered grading, and corrected these readings (scratch scripts a2-a10.py, not committed):
- **The excess is in the mixture-EIV model, not the reference.** The estimator rows use the same
  end-state pairing as the matched-row truth, so the pairing cannot explain a gap between them.
  With truth displacement: OLS 0.401 / 0.564 / 0.924; mixture + background on noise-free truth
  curvature 0.422 / 0.592 / 0.970; rim-only EIV 0.428 / 0.635 / 1.157; four-indicator EIV
  0.454 / 0.642 / 1.162; rim de-attenuation with the frozen noise model 0.393 / 0.574 / 0.964.
  About +5% of the general excess comes from the background term and about +20% from the EIV
  likelihood (likely a size-independent latent prior while the latent spread falls with face
  size; not verified). The ratio errors have the same source (truth-displacement EIV ratios
  0.390 / 0.552). The matched-row truth stays the (b) reference, as pre-registered.
- **The latent curvature is not consistent.** On T2 rows the calibrated D3 1.5 h, D3 2 h and
  taubin read 0.80 / 0.88 / 0.74 of truth while the rim reads 0.98 to 1.02; D3 and taubin errors
  correlate at 0.39. Free loadings near 1 signal a misfitting factor model.
- **Rim scale on T2.** Calibrated rim against truth is 1.006 / 1.004 / 0.937 by class, 0.97 to
  1.03 for faces of 8 to 256 h^2 and 0.67 to 0.71 below 8 h^2 (5% of rows, 0.5% of area weight).
  T2 runs on a single q bin (12,178 of 12,184 rows have q >= 0.8). T2's energies (1 : 0.7 : 0.6)
  give Young angles of about 107 to 145 degrees, not 120; the 120-degree beds were the closer
  choice, and T2 itself confirms the scale.
- **Survival.** Truth is finite on 4,234 of 5,427 grain-term rows; on strictly paired rows the
  errors are +25.5 / +11.6 / +13.7%. The vanishing time is T2's truth (oracle timing; real data
  only bound it within the interval). 660 of 1,167 grains are usable (403 touch the wall, 171
  have open edges). The twin failure is structural: one grain rate is shared by all of a grain's
  faces, so twin faces inherit a mostly general mix. (e) fails.
- **Displacement.** The piece rule almost never acts on T2 (0.24% of rays rejected; piece arm
  0.828 against 0.825 with no rule). The error is 290 rows (2.4%) off by more than 3 h: 242 have
  one side with a single piece, where `geom.piece_ray` skips the rule (it applies only when the
  destination has more than one piece, against its docstring), and 33 are single-piece faces
  with far landings. Dropping those rows gives slope 1.001. The tests cover only 2 to 2 pieces.
- **Run notes.** Four orphaned multiprocessing workers (PPID 1, idle, cwd gg-bm-t1v) predate
  M1b; left for the owner.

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

- **Free loadings** of D3 1.5 h, D3 2 h and taubin against the calibrated rim are 0.997, 0.995
  and 0.973, but on T2 those indicators read 0.74 to 0.88 of truth (corrections above).
- **Superseded (review):** the excess is in the mixture-EIV model, not the reference. Truth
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
- **The exact-bed pass did not transfer** because of a code gap: the rule is skipped when one
  side has a single piece (corrections above). The mixture's background absorbs most of these rows,
  so the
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
