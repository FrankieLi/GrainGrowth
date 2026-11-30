# D4 findings: Eulerian level-set estimators

Branch `feature/boundary-motion-d4`. Gate: every clause of the PLAN.md D4 judging rule passes.
Decisions D-20261130-N61 (method), N62 (recommended settings), N63 (gate reading, scaling and
junctions), N69 (review fixes: coarea weight, coverage-aware comparisons). Numbers below are from
the review-fixed run (commit 1211af3).

![D4 error study](results/d4_study.png)

Panels:
- (a) Face kappa relative RMS (matched truth) against sigma/h, spheres and tilted cylinders at
  h = 2 um, ind arm; o corrected, x raw.
- (b) Relative bias of |kappa| against (sigma/R)^2 for the raw and corrected variants, with
  the level-set shift model (sphere (sigma/R)^2, cylinder (sigma/R)^2/4).
- (c) Per-voxel kappa noise on the inclined plane against sigma, with the error model
  h^2/(sqrt12 sigma^3) dotted.
- (d) Face displacement relative RMS on the T0 flows at h = 4 um, lag 1, for the three
  displacement variants; dash-dot lines are D1 l1local.
- (e) T1 face curvature RMS (ind corr, h = 2 um) against sigma/h; dash-dot lines are D3 off at
  r = 3 h.
- (f) Per-voxel error against the distance to the nearest third grain (in sigma), network
  geometries pooled, h = 2 um, relative to the far field.

Reproduce (beds about 2 minutes, study 409 to 487 s on 3 cores, tests about 20 s):

```bash
uv run --group dev python -W ignore scripts/boundary_motion/t0/run_bed.py --out runs/t0 \
    --results runs/t0/results
uv run --group dev python -W ignore scripts/boundary_motion/t1/run_t1.py --out runs/t1 \
    --results runs/t1/results
uv run --group dev python -W ignore scripts/boundary_motion/t1v/run_t1v.py --out runs/t1v \
    --only driven --jobs 1 --results runs/t1v/results
uv run --group dev python -W ignore scripts/boundary_motion/d4/run_d4.py --out runs/d4
uv run --group dev pytest -q tests     # 105 tests
```

`--results <dir>` writes the CSVs, the JSON and the plot elsewhere. `--parts none` re-runs
only the analysis from `runs/d4/rows.json`.

## Method (`python/ggm/motion/direct_d4.py`)

**Per-grain field.** Each grain g gets a smooth field f_g at an explicit scale sigma, the
standard deviation of a Gaussian, in voxels:
- `ind`: the smoothed indicator G * chi_g.
- `sd`: the smoothed signed distance. It comes from the Euclidean distance transform: the
  distance from a voxel centre to the nearest voxel centre of another label, less half a voxel.

**Local pair.** At each voxel the two grains with the largest fields form the pair (p, q),
with p < q, and phi = f_p - f_q.
- **Curvature.** kappa = div(grad phi/|grad phi|) = (|g|^2 tr H - g.H g)/|g|^3, which has the
  D-N23 sign. g and H are exact derivatives of the smoothed field (separable Gaussian
  derivative filters, kernels cut at 6 sigma).
- **Distance to the boundary.** x (voxels, positive in p) is sigma sqrt2 erfinv(phi) for
  `ind`, which inverts the profile of a smoothed plane, and (psi_p - psi_q)/2 for `sd`.

**Face means.** Each voxel within |x| < B = 1.5 voxels of the zero level carries the weight
cos^2(pi x/(2B)) |grad x|. By the coarea formula, sum w h^3/(B h) is the face area and the
weighted mean is the area-weighted face mean. With 2B an integer the lattice sum is exact for
an axis-aligned plane at any offset; rational tilts vary by about +-0.7% with offset. The
|grad x| factor was added in review: without it the sd arm overstated area by 5-11% (sphere
R 40 at h 2: 1.105 before, 0.998 after; ind 0.997 before, 1.0006 after). Per-voxel |grad x| is
weakly correlated with the kappa noise, which shifts sphere face-mean kappa by 0.04-0.06%;
a per-face mean |grad x| would fix the area without that shift (open, D-N69).

**Curvature variants.**
- `raw`: the level-set kappa at the voxel.
- `corr`: two corrections, in order.
  - Carry the curvature back to the zero level by the parallel-surface rule
    k(s) = k/(1 - k s).
  - Undo the smoothing shift. Smoothing moves the zero level by t = (sigma^2/2) kappa: heat
    flow is mean-curvature flow, and the same holds for the indicator and for the distance.
    Solving k_i = k'_i/(1 + k'_i t) by fixed point removes it.
  - k1^2 + k2^2 is taken per face as mean(kk2) - var(kappa), because per-voxel noise adds
    the same variance to both. Taken per voxel instead, the noise biased |kappa| by up to
    1.4% at R/h = 40.

**Displacement variants.** They are computed at voxels where both states have the same pair
and |x_mid| < B.
- `raw`: d = x1 - x0.
- `norm`: d / |grad x_mid|, the plan's -(dphi/dt)/|grad phi|.
- `corr`: norm - (sigma^2/2)(kappa1 - kappa0).

**Masks.** Voxels within 3 sigma + B of a third grain or of a wall are left out by default.
The junction and wall distances are returned per voxel, so a caller can choose another mask.

**Two defects found and fixed while building it:**
- **Kernel truncation.** Gaussian kernels cut at scipy's default 4 sigma bend the level set of
  a plane: kappa about -2.5e-4 per um at h = 2 um for the ind arm, constant in sigma. That is
  as large as 1% of an 80 um sphere's curvature. Cutting at 6 sigma removes it: the raw
  80 um sphere at sigma = 4 um then matches the shift model, -6.25e-5 per um.
- **Slope of the distance transform.** Near a voxelized surface the EDT grows with slope
  0.90 to 0.92, not 1: the nearest voxel centre on the other side overshoots most at the
  surface itself. So the sd raw displacement is 10% low (plane_translate -0.41 um of 4).
  Dividing by |grad x| fixes it.

## Gate

| clause | result | pass |
|---|---|---|
| scored by the evaluator with intervals over R/h, v dt/h and smoothing scale | `d4_analytic.csv`: 10 shapes x 2 h x 5 sigma x 2 arms x 2 variants, 4 placements; `d4_flows.csv`: 5 flows x 2 h x lags 1-2 x 4 sigma x 2 arms x 3 variants, 8 (h 4) / 4 (h 2) seeds; `d4_t1.csv`: 6 geometries x 2 h x 4 sigma, all 6 states, placements 2 (h 4) / 1 (h 2); 95% bootstrap over runs, then faces (500 resamples) | yes |
| best scale named | curvature ind corr sigma = 1.5 h; displacement ind norm sigma = 1 h (ind corr 1.5-2 h on isolated curved faces); per regime in `d4_best.csv`, picked only among settings with at least the recommended setting's face coverage | yes |
| measured error scaling against the error model | table below, `d4_scaling.csv` | yes |
| behaviour at triple junctions | section below, `d4_junction.csv` | yes |
| under 30 minutes | 487 s for the study, plus about 3 minutes for the beds | yes |

## Error scaling against the error model

The model smooths over a patch of size s (here sigma):
- position: noise sigma_x ~ (h/sqrt12)(h/s), bias b_x ~ kappa s^2/2;
- curvature: noise sigma_kappa ~ h^2/(sqrt12 s^3), bias b_kappa ~ kappa^3 s^2.

| term | expected | measured (`d4_scaling.csv`) |
|---|---|---|
| raw face kappa bias against sigma | s^2 (b_kappa ~ kappa^3 s^2) | slope 1.4 to 4.4 (ind), 0.5 to 1.7 (sd; its fourth-order terms are larger); magnitude: sphere (sigma/R)^2, as the shift t = (sigma^2/2) kappa predicts (panel b) |
| corrected face kappa bias | (second order removed) | at most 0.82% (ind, sphere 20 at h 4, 1 h) and 0.59% (sd) for sigma/R <= 0.2; at most 0.43% and 0.50% for R/h >= 8 (panel b) |
| per-voxel kappa noise against sigma | -3 | plane -3.65 (ind), -3.59 (sd); spheres and tilted cylinder -2.6 to -3.2 at h 2, flatter at h 4 where sigma/R is not small |
| per-voxel kappa noise against h, fixed sigma | +2 | plane 2.4 (sigma 4 um) and 3.2 (8 um); spheres 1.4 to 2.1; tilted cylinder 2.0 to 2.3 |
| per-voxel kappa noise, magnitude | h^2/(sqrt12 sigma^3) | 0.16 to 0.18 of the model on the plane, 0.3 to 0.4 on curved shapes |
| per-voxel displacement noise against sigma | -1 | plane_translate -2.0 to -2.3; sphere_shrink -1.0 at h 2, but +0.48 (ind) and +1.24 (sd) at h 4, where noise rises with sigma |
| per-voxel displacement noise against h | +2 | 1.9 to 2.1 |
| per-voxel displacement noise, magnitude | (h/sqrt12)(h/sigma) | 0.09 to 0.15 of the model (plane) |
| face displacement bias against sigma (norm, sphere_shrink, h 2) | s^2 (the shift differs between states) | slope 2.4 to 2.6 |

- **Why displacement noise falls faster than the model.** It falls as sigma^-2, not
  sigma^-1, and is 10 times smaller. The staircase errors of a digitized surface are
  anticorrelated, not independent per voxel: the sum over a patch is bounded. D3 found the
  same: its face-level noise was about 100 times below an independent-patch model.
- **Single faces.** As in D3, the face error on single faces is bias, not noise. The face
  spread over placements is 1e-6 to 1e-4 per um.

## Curvature: best scale per R/h (`d4_best.csv`, `d4_ranking.csv`)

The criterion is the quadratic mean of the matched relative RMS over the sphere, tilted
cylinder and torus at each R/h, with both spacings pooled; a setting is eligible only if its
face coverage is at least that of ind corr 1.5 h.

| R/h | best | relative RMS | ind corr 1.5 h (recommended) |
|---|---|---|---|
| 2.5 | sd corr 1 h | 0.96% | below the D4 floor |
| 4 | ind corr 1 h | 0.34% | below the D4 floor |
| 5 | ind corr 1.5 h | 0.23% | 0.23% |
| 8 | ind corr 1 h | 0.057% | 0.14% |
| 10 | see `d4_best.csv` | 0.12% | 0.22% |
| 16 | ind raw 1 h | 0.011% | 0.048% |
| 20 | see `d4_best.csv` | 0.034% | 0.15% |
| 40 | see `d4_best.csv` | 0.015% | 0.13% |

Setting ranking on a fixed bed set (`d4_ranking.csv`, quadratic mean / worst):

| bed set | setting | quadratic mean | worst |
|---|---|---|---|
| 16 beds, R/h >= 5, sigma <= 2 h | ind corr 1.5 h | 0.18% | 0.32% |
| | sd corr 1 h | 0.32% | 0.59% |
| | sd corr 1.5 h | 0.34% | 0.79% |
| | ind corr 1 h | 0.41% | 0.83% |
| | ind corr 2 h | 0.53% | 1.47% |
| | ind raw 1 h | 1.11% | 2.70% |
| 13 beds, R/h >= 8, all sigma | ind corr 2 h | 0.16% | 0.34% |
| | ind corr 1.5 h | 0.16% | 0.32% |
| | sd corr 1.5 h | 0.17% | 0.36% |
| | ind corr 3 h | 0.45% | 1.04% |

ind corr 1.5 h is the most robust single setting; per bed, a larger sigma or the sd arm often
does better. Below R/h = 5 nothing is reliable, as in D3. The inclined plane (absolute kappa
error) gives -1.5e-5 per um at h 4 and +2.4e-5 per um at h 2 (ind corr 1.5 h).

## Curvature against D3 (`d4_compare.csv`)

Matched relative RMS, analytic beds; all rows have full coverage and 4 placements. * marks a
D3 ball outside its valid range (2 r > R, D-N52); torus 16 at h 4 is below D4's own R/h floor.

| bed | h | D4 ind corr 1.5 h | D4 best, coverage-gated (setting) | D3 off r = 2 h | D3 off r = 3 h |
|---|---|---|---|---|---|
| sphere 20 | 4 | 0.19% | 0.14% (sd corr 1 h) | 0.61% | 0.27%* |
| sphere 20 | 2 | 0.32% | 0.14% (sd corr 1.5 h) | 0.34% | 0.19% |
| sphere 40 | 4 | 0.27% | 0.10% (sd corr 1.5 h) | 0.24% | 0.041% |
| sphere 40 | 2 | 0.19% | 0.018% (ind raw 1 h) | 0.26% | 0.079% |
| sphere 80 | 4 | 0.19% | 0.018% (ind raw 1 h) | 0.33% | 0.10% |
| sphere 80 | 2 | 0.14% | 0.0074% (sd corr 3 h) | 0.21% | 0.080% |
| tilted cylinder 40 | 4 | 0.11% | 0.071% (ind corr 2 h) | 0.43% | 0.99% |
| tilted cylinder 40 | 2 | 0.069% | 0.032% (ind corr 3 h) | 0.15% | 0.29% |
| tilted cylinder 80 | 4 | 0.084% | 0.039% (sd corr 2 h) | 0.20% | 0.20% |
| tilted cylinder 80 | 2 | 0.12% | 0.016% (sd corr 4 h) | 0.21% | 0.065% |
| torus tube 16 (R/h 4, below D4 floor) | 4 | 0.99% | 0.34% (ind corr 1 h) | 3.2% | 6.8%* |
| torus tube 16 | 2 | 0.14% | 0.068% (ind corr 1 h) | 1.15% | 1.49% |
| torus tube 32 | 4 | 0.14% | 0.043% (ind corr 1 h) | 0.96% | 1.40% |
| torus tube 32 | 2 | 0.048% | 0.011% (ind raw 1 h) | 0.38% | 0.38% |

Face RMS on the T1 geometries (per um; D3 from `d3_t1.csv`, which scored states s0 and s5 with
3 placements, while D4 scored all 6 states with 2 (h 4) or 1 (h 2) placements, so these rows are
indicative only):

| geometry | h | RMS kappa | D4 ind corr 1.5 h (coverage) | D4 best, coverage-gated | D3 off 2 h | D3 off 3 h (coverage) |
|---|---|---|---|---|---|---|
| sphere | 4 | 0.030 | 4.2e-5 (100%) | 8.5e-6 (sd corr 1.5 h) | 1.5e-4 | 4.2e-5 (100%) |
| sphere | 2 | 0.030 | 3.6e-5 | 7.4e-6 (sd corr 2 h) | 1.6e-4 | 6.1e-5 |
| cylinder | 4 | 0.014 | 3.8e-5 | 1.5e-5 (ind corr 3 h) | 1.6e-5 | 8.7e-5 |
| cylinder | 2 | 0.014 | 5.9e-5 | see `d4_t1.csv` | 6.4e-5 | 1.6e-5 |
| tricrystal | 4 | 0.0032 | 1.2e-3 | see `d4_t1.csv` | 7.5e-4 | 6.0e-4 |
| tricrystal | 2 | 0.0032 | 2.2e-4 | see `d4_t1.csv` | 3.5e-4 | 8.3e-4 |
| four grains | 4 | 0.0005 | 5.6e-4 | see `d4_t1.csv` | 4.2e-4 | 6.2e-4 |
| four grains | 2 | 0.0005 | 2.3e-4 | see `d4_t1.csv` | 2.4e-4 | 2.8e-4 |
| Voronoi (flat) | 4 | 0 | 1.5e-3 (83%) | 1.5e-3 (ind corr 1.5 h, 83%) | 1.6e-3 | 4.5e-4 (82%) |
| Voronoi (flat) | 2 | 0 | 4.9e-4 (99%) | 4.8e-4 (sd corr 1.5 h, 99%) | 3.4e-4 | 2.8e-4 (98%) |
| driven Voronoi | 4 | 0.0083 | 3.3e-3 (91%) | 2.4e-3 (sd corr 1 h, 100%) | not run | not run |
| driven Voronoi | 2 | 0.0083 | 1.6e-3 (100%) | see `d4_t1.csv` | not run | not run |

**Reading.**
- **Tori and tilted cylinders.** D4 at its recommended setting beats D3's off arm at both
  radii on every torus and on the tilted cylinders, except tilted cylinder 80 at h 2, where
  D3 at 3 h wins (0.065% against 0.12%).
- **Spheres.** D3 off at 3 h beats D4 ind corr 1.5 h on 5 of 6 spheres (20 at h 2, 40 and 80
  at both h); D4 wins sphere 20 at h 4 only against D3 at 2 h, since D3 at 3 h is outside its
  valid range there. With a per-bed choice of setting D4 is lower on every sphere, but that
  choice is made on the scored data.
- **Junction geometries.** The two estimators are comparable. Both sit on the same floor of
  2e-4 to 6e-4 per um, the gap between an interior mean and the whole-face truth that D3
  described. The sd arm is the better one near junctions.

## Displacement (`d4_flows.csv`, `d4_t1.csv`, `d4_compare.csv`)

Lag 1, evaluator RMS in um; relative RMS in brackets. D1 numbers are from `d1_summary.csv`,
which used 16 (T0) or 8 (T1) seeds and lags 1 to 4. D4 uses 8/4 seeds (T0, h 4/2) and 2/1
placements times 5 state pairs (T1).

| bed | h | abs(d)/h | D4 ind norm 1 h | D4 ind corr 1.5 h | D4 best (setting) | D1 l1local | D1 l1face | D1 smooth |
|---|---|---|---|---|---|---|---|---|
| sphere_shrink | 4 | 1.28 | 0.126 (2.6%) | 0.061 (1.3%) | 0.061 (ind corr 1.5 h) | 0.068 | 0.917 | 0.115 |
| sphere_shrink | 2 | 2.55 | 0.020 (0.4%) | 0.013 (0.3%) | 0.012 (ind corr 2 h) | 0.031 | 0.764 | 0.021 |
| cylinder_shrink | 4 | 1.28 | 0.231 | 0.217 | 0.212 (sd corr 1 h) | 0.194 | 0.654 | 0.192 |
| cylinder_shrink | 2 | 2.55 | 0.050 | 0.050 | 0.045 (sd corr 3 h) | 0.068 | 0.547 | 0.056 |
| plane_translate | 4 | 1.00 | 0.0135 | 0.0146 | 0.0130 (ind raw 1 h) | 0.0151 | 0.0113 | 0.0318 |
| plane_translate | 2 | 2.00 | 0.0004 | 0.0010 | 0.0004 (ind norm 1 h) | 0.0086 | 0.0064 | 0.0139 |
| plane_slow | 4 | 0.25 | 0.0074 | 0.0111 | 0.0070 (sd norm 3 h) | 0.0028 | 0.0015 | 0.0077 |
| plane_slow | 2 | 0.50 | 0.0004 | 0.0001 | 0.0001 (ind corr 1.5 h) | 0.0029 | 0.0026 | 0.0038 |
| T1 sphere | 4 | 1.15 | 0.027 | 0.024 | 0.024 (ind corr 1.5 h) | 0.037 | 1.07 | 0.024 |
| T1 sphere | 2 | 2.3 | 0.0089 | 0.010 | 0.0089 (ind norm 1 h) | 0.029 | 0.829 | 0.013 |
| T1 cylinder | 4 | 1.1 | 0.094 | 0.096 | 0.093 (ind norm 1.5 h) | 0.165 | 0.671 | 0.167 |
| T1 cylinder | 2 | 2.2 | 0.050 | 0.050 | 0.048 (sd corr 3 h) | 0.066 | 0.612 | 0.068 |
| T1 tricrystal | 4 | 0.64 | 0.012 | 0.0046 | 0.0046 (ind corr 1.5 h) | 0.032 | 0.060 | 0.070 |
| T1 tricrystal | 2 | 1.3 | 0.0069 | 0.0072 | 0.0021 (sd corr 2 h) | 0.023 | 0.055 | 0.021 |
| T1 four grains | 4 | 0.18 | 0.149 (17%) | 0.219 | 0.121 (sd raw 1 h) | 0.057 | 0.056 | 0.065 |
| T1 four grains | 2 | 0.36 | 0.057 (6.4%) | 0.089 | 0.054 (sd corr 1 h) | 0.030 | 0.027 | 0.037 |
| T1 Voronoi | 4 | 0.35 | 0.057 (3.4%) | 0.078 | 0.053 (sd norm 1 h) | 0.052 | 0.048 | 0.124 |
| T1 Voronoi | 2 | 0.7 | 0.012 (0.7%) | 0.016 | 0.012 (ind norm 1 h) | 0.034 | 0.030 | 0.066 |
| T1 driven Voronoi | 4 | 0.66 | 0.306 (12%) | 0.381 | 0.304 (sd norm 1 h) | not scored | | |
| T1 driven Voronoi | 2 | 1.3 | 0.202 (8%) | 0.257 | 0.200 (sd norm 1 h) | not scored | | |

- **Displacement arms and variants.**
  - Pooled over all beds at lag 1, sigma = 1 h is best: about 5.4% quadratic-mean relative
    RMS, with arms and variants tied. Every larger sigma is worse.
  - On isolated curved faces the shift correction pays at 1.5 to 2 h: sphere_shrink 0.061
    and 0.012 um, against D1 l1local 0.068 and 0.031.
  - The sd raw variant is 10% low everywhere, from the EDT slope.
- **Where D4 beats D1.** At h = 2 um it beats D1 by 1.25 times (cylinder_shrink) to 22 times
  (plane_slow), except on the four-grain geometry, where D1 is 2 times better. At h = 4 um D4
  wins on sphere_shrink (0.061 against 0.068 um), the T1 cylinder (1.8 times) and the
  tricrystal (7 times) and ties on the T1 sphere; D1 wins on cylinder_shrink (1.1 times),
  plane_translate (1.15 times), the T1 Voronoi (1.1 times), plane_slow (4.7 times) and the
  four grains (2.2 times). "Best" settings are coverage-gated; the T1 h 2 rows rest on one
  placement.
- **Where D1 wins.** The four-grain geometry (sub-voxel motion, faces dominated by junction
  regions, a spatially varying advecting field) and the driven Voronoi. On faces that bend,
  with displacement varying along the face, the interior-only face mean misses the
  whole-face truth. Leaving the junction mask off brings the driven Voronoi from 0.20 to
  0.165 um at h 2.

## Junctions (`d4_junction.csv`)

Per-voxel error against the nearest truth triangle of the same face, binned by the distance
to the nearest third grain, network geometries pooled (tricrystal, four grains, Voronoi,
driven Voronoi), h = 2 um.

| quantity, setting | 0-1 sigma | 1-2 sigma | 2-3 sigma | 3-4 sigma | 4-6 sigma | > 6 sigma |
|---|---|---|---|---|---|---|
| kappa RMS (1/um), ind 1.5 h | 0.047 | 0.032 | 0.018 | 0.017 | 0.017 | 0.020 |
| kappa RMS (1/um), sd 1.5 h | 0.029 | 0.024 | 0.016 | 0.015 | 0.015 | 0.017 |
| kappa bias (1/um), ind 1.5 h | +0.0043 | +0.0018 | +0.0003 | -0.0001 | +0.0003 | -0.0001 |
| displacement RMS (um), ind 1 h | 0.34 | 0.31 | 0.28 | 0.27 | 0.26 | 0.23 |
| displacement RMS (um), ind 2 h | 0.26 | 0.18 | 0.15 | 0.14 | 0.13 | 0.12 |

- **Curvature near a junction.** The error grows within 2 sigma of a third grain (2.4 times
  at 0-1 sigma for ind, 1.7 times for sd) and carries a positive bias there. Beyond
  2-3 sigma it is flat, so the default mask of 3 sigma + B is conservative.
- **The mask matters for curvature.** On the flat Voronoi faces at h = 2 um the face RMS is
  4.9e-4 per um with the mask and 5.0e-3 without it. Coverage is 99% at h 2 and 83% at h 4.
  The test geometry shows the same (`test_three_grains_junction_mask`): at 2 sigma + B a
  third grain still bends the level set by 3e-3 per um for ind; at 4 sigma it is down to
  5e-5.
- **The sd arm** is less disturbed next to the junction (its RMS rises less) but decays more
  slowly with distance.
- **Displacement** rises gently toward junctions (1.5 times at 0-1 sigma). The mask helps
  the tricrystal (0.013 against 0.044 um at h 4) but hurts where faces are small and their
  motion varies (driven Voronoi), because the masked mean no longer represents the face.

## Built

| piece | where |
|---|---|
| fields, local pair, curvature, displacement, smoothing correction, face means, estimator outputs | `python/ggm/motion/direct_d4.py` |
| study (analytic curvature, T0 flows, T1 geometries, junction bins, scaling, best scale, comparison, plot) | `scripts/boundary_motion/d4/run_d4.py` |
| tests (11) | `tests/motion/test_direct_d4.py` |
| results | `results/d4_analytic.csv`, `d4_flows.csv`, `d4_t1.csv`, `d4_junction.csv`, `d4_scaling.csv`, `d4_best.csv`, `d4_compare.csv`, `d4_gate.json`, `d4_study.png` |

No shared module was edited.

## Open items

- **A junction-aware face mean.** For example, extrapolate the interior mean to the whole
  face, or report the truth over the region the estimator sees. It decides the network
  displacement comparison with D1 (four grains, driven Voronoi) and the curvature floor
  shared with D3.
- **Head-to-head with mesh estimators (R1).** Use the ind corr 1.5 h curvature and the
  ind norm 1 h displacement, with ind corr 1.5-2 h on curved faces, on the same beds.
- **Not tested:** label noise, missing voxels, layer shifts and anisotropic voxels.
  `direct_d4` assumes cubic voxels. The smoothed indicator should tolerate label noise much
  as D1's smooth arm did; this needs measuring.
- **The corrected curvature over-corrects slightly** on spheres (+0.1 to +0.2% matched
  relative bias at 1.5 h). It is a fourth-order term of the level-set shift not modelled
  here.
- **Sparse T1 sampling.** The T1 rows use 2 (h 4) and 1 (h 2) random grid origins, so T1
  intervals are wide. A rerun (review) and an analysis-only rerun reproduced every file byte
  for byte.
- **Per-face coarea weight.** Replace the per-voxel |grad x| by its face mean to remove the
  0.04-0.06% shift it introduces (D-N69).
