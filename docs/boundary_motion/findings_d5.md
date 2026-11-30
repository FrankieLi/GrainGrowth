# D5 findings: parametric band fit per face

Branch `feature/boundary-motion-d5`. **Gate: not passed.** D5 is kept as a documented negative
result and is not carried into S1 (D-20261130-N86).
- The per-face error bars are calibrated pooled for curvature only after an out-of-sample factor.
- They miss for displacement at 95% and per bed group for both quantities.
- Accuracy is below D4 and D3 for curvature and below D4 on planar displacement.
- Review found that the two largest defects (the curvature offset and the near-wall
  displacement bias) come from the implementation, not the method: lexicographic choice of patch
  centres and a hard, lattice-tied mask edge. With centres in random order and the whole disc
  clear, the plane at h 2 reaches 6.1e-5 per um (committed 5.3e-4) and the tilted cylinder 80 at
  h 2 reaches 0.78% (committed 4.3%), still worse than D4's 0.12%. So the gate failure stands,
  but the margins below are inflated by those defects.

Decisions D-20261130-N82 (method), N83 (settings, cost), N84 (gate reading), N86 (merged as a
negative result).

![D5 study](results/d5_study.png)

Panels:
- (a) Analytic face kappa relative RMS against R/h on the faces every arm estimated. Large
  hollow markers are rows outside an arm's valid range:
  - D5 needs rho <= R/2;
  - D3 needs 2 r <= R;
  - D4 needs R/h >= 5.
- (b) Face displacement RMS at lag 1 on the T0 flows and T1 geometries (o h 4, x h 2), at equal
  coverage.
- (c) T1 face curvature RMS at equal coverage.
- (d), (e) z = (estimate - truth) / sigma for D5-r6 over all faces, raw and with the
  out-of-sample factor; N(0, 1) dotted.
- (f) Coverage of the nominal 68% (open) and 95% (filled) intervals per bed group. The green
  bands are +-5 points.

## Gate (PLAN.md, D5)

| clause | result | pass |
|---|---|---|
| scored by the evaluator on T0 and T1 at h 4 and 2 um | `d5_analytic.csv`: 10 shapes x 2 h x 5 arms. `d5_flows.csv`: 5 flows x 2 h x lags 1-2 x 5 arms. `d5_t1.csv`: 6 geometries x 2 h x 2 quantities | yes |
| same beds, seeds and lags as D1, D3, D4, equal coverage | D4's bed loaders and random streams are imported. D4, D3 and D1 run on the same measured volumes. The "common" columns score only the faces every compared arm estimated (D5-r6-nomask excluded from the intersection) | yes |
| coverage of nominal 68% and 95% within 5 points | raw: curvature 87%/99%, displacement 83%/94%. Out-of-sample factor: curvature 65%/94% (pass), displacement 66%/83% (95% misses by 12). Per group both miss (below) | no |
| z-score spread near 1 | raw sd 0.68 (curvature), 1.0 (displacement; 1.4826 MAD 0.51). Out of sample 1.1 and 1.9 (MAD 1.0, 0.96) | partly |
| cost reported | `d5_cost.csv` (patches, kept, Newton iterations); wall times below | yes |
| under an hour of compute | about 77 minutes of wall time on 3 cores, 17 of them in two aborted runs. The final network run took 28 minutes, over the 15-minute rule | no |

## Calibration of the per-face error bars (`d5_calibration.csv`, D5-r6)

The error bar is sigma = sqrt(sigma_fit^2 + sigma_cov^2), fixed before scoring.
- The out-of-sample factor is 1.4826 MAD(z) over all faces at the other spacing:
  - curvature 0.620 (applied at h 4) and 0.688 (h 2);
  - displacement 0.544 and 0.515.
- The raw bars are about 1.5 to 1.9 times too wide in the bulk but miss heavy tails.

| quantity | group | n | raw 68 / 95 | raw z sd | out-of-sample 68 / 95 | out-of-sample z sd |
|---|---|---|---|---|---|---|
| curvature | analytic | 36 | 78% / 100% | 0.52 | 69% / 94% | 0.76 |
| curvature | T1 isolated | 36 | 86% / 100% | 0.55 | 72% / 89% | 0.86 |
| curvature | T1 network | 979 | 87% / 99% | 0.67 | 64% / 94% | 1.1 |
| curvature | all | 1051 | 87% / 99% | 0.68 | 65% / 94% | 1.1 |
| displacement | T0 flows | 372 | 71% / 89% | 1.4 | 52% / 72% | 2.6 |
| displacement | T1 isolated | 30 | 47% / 80% | 2.0 | 37% / 47% | 3.8 |
| displacement | T1 network | 810 | 89% / 97% | 0.76 | 73% / 90% | 1.4 |
| displacement | all | 1212 | 83% / 94% | 1.0 | 66% / 83% | 1.9 |

**The between-patch scatter as the error bar** is worse raw: curvature 43%/71%, displacement
48%/73%. Scaled out of sample it reaches 65%/92% and 67%/88%.

**Reading.**
- The quantisation model overstates lattice noise. As in D3 and D4, staircase errors are
  anticorrelated.
- The tails come from biases the fit cannot see: the plane offsets, the near-wall patches
  (below) and, on networks, coverage.
- One global factor cannot fix both. Calibration differs by bed group by up to 35 points.

**Statistics.**
- Intervals in the CSVs are 95% bootstraps over runs, then faces (500 resamples).
- A run is one placement x state (T1) or one seed x state pair (T0). States within a placement
  share the grid offset and are correlated, so the intervals understate placement scatter.
- The h 2 T1 rows rest on one placement.

## Accuracy at equal coverage

### Analytic curvature (`d5_analytic.csv`)

Relative RMS over 4 placements. * marks a row outside the arm's valid range.

| bed | h | D5-r6 | D5-r4 | D4 ind corr 1.5 h | D3 off 2 h | D3 off 3 h |
|---|---|---|---|---|---|---|
| sphere 20 | 4 | 0.19%* | 0.77%* | 0.19% | 0.46% | 0.13%* |
| sphere 40 | 2 | 0.68% | 0.71% | 0.19% | 0.33% | 0.081% |
| sphere 80 | 4 | 0.45% | 1.2% | 0.19% | 0.30% | 0.13% |
| sphere 80 | 2 | 0.37% | 1.2% | 0.14% | 0.23% | 0.088% |
| tilted cylinder 80 | 4 | 1.4% | 5.6% | 0.084% | 0.15% | 0.27% |
| tilted cylinder 80 | 2 | 4.3% | 11.5% | 0.12% | 0.048% | 0.075% |
| torus 32 | 4 | 3.7%* | 0.62% | 0.097% | 1.1% | 1.6% |
| torus 32 | 2 | 1.0% | 0.53% | 0.11% | 0.48% | 0.43% |
| inclined plane (abs, 1/um) | 4 | 2.7e-4 | 1.7e-3 | 3.3e-5 | 3.5e-5 | 1.4e-5 |
| inclined plane (abs, 1/um) | 2 | 5.3e-4 | 4.3e-3 | 2.4e-5 | 5.5e-5 | 2.5e-5 |

As committed, D5 is 1.5 to 90 times worse than the better of D4 and D3 on every bed with
R/h >= 5; the defects above inflate that range (with them fixed the tilted cylinder is about
6 times worse than D4 rather than 36).

The inclined plane and the tilted cylinders share a kappa offset of about +1e-3 per voxel:
- plane: +2.7e-4 per um at h 4 and +5e-4 per um at h 2;
- tilted cylinder 80 at h 2: -0.0119 against -0.0125 per um.

This offset, not noise, sets the cylinder and plane rows. Review traced it to the patch-centre
choice: `patch_centres` picks centres greedily in lexicographic order, which biases where centres
sit relative to the staircase (interior patches -2.3e-3 per voxel, sign flipping with an inverted
volume), plus truncated patches near walls (+2e-3 per voxel). The band reference and frame are
ruled out (true normal and flat f0 leave it). Shuffled centres bring the h 4 plane from bias
2.2e-4 / RMS 2.7e-4 to -3e-5 / 1.4e-4 per um.

### Displacement, lag 1, um (`d5_flows.csv`, `d5_t1.csv`)

| bed | h | D5-r6 | D5-r4 | D5-r6 no mask | D4 ind norm 1 h | D4 ind corr 1.5 h | D1 l1local |
|---|---|---|---|---|---|---|---|
| sphere_shrink | 4 | 0.058 | 0.066 | | 0.126 | 0.061 | 0.081 |
| sphere_shrink | 2 | 0.012 | 0.013 | | 0.020 | 0.013 | 0.034 |
| cylinder_shrink | 4 | 0.205 | 0.228 | | 0.231 | 0.217 | 0.215 |
| cylinder_shrink | 2 | 0.052 | 0.057 | | 0.050 | 0.050 | 0.062 |
| plane_translate | 4 | 0.047 | 0.082 | | 0.0135 | 0.0146 | 0.0175 |
| plane_translate | 2 | 0.033 | 0.056 | | 0.0004 | 0.0010 | 0.0079 |
| plane_slow | 4 | 0.020 | 0.079 | | 0.0074 | 0.011 | 0.0083 |
| plane_slow | 2 | 0.0030 | 0.0074 | | 0.0004 | 0.0001 | 0.0015 |
| T1 sphere | 4 | 0.0225 | 0.029 | 0.0225 | 0.027 | | 0.039 |
| T1 sphere | 2 | 0.012 | 0.011 | 0.012 | 0.0089 | | 0.034 |
| T1 cylinder | 2 | 0.053 | 0.052 | 0.052 | 0.050 | | 0.056 |
| T1 tricrystal | 2 | 0.0021 | 0.010 | 0.032 | 0.0069 | | 0.024 |
| T1 four grains | 4 | 0.138 | | 0.074 | 0.150 | | 0.076 |
| T1 four grains | 2 | 0.048 | | 0.025 | 0.057 | | 0.019 |
| T1 Voronoi | 4 | 0.065 | | 0.056 | 0.049 | | 0.045 |
| T1 Voronoi | 2 | 0.027 | | 0.071 | 0.012 | | 0.033 |
| T1 driven Voronoi | 4 | 0.312 | | 0.092 | 0.297 | | 0.076 |
| T1 driven Voronoi | 2 | 0.171 | | 0.077 | 0.202 | | 0.040 |

**Coverage on the Voronoi at h 4.** D5-r6 keeps 81-83% of the faces, D4 83-96% and D1 100%. The
common faces are 202-237.

**Sphere and cylinder.** D5 ties or beats D4 on the shrinking sphere at both lags; at lag 2,
h 2, it scores 0.0095 against 0.019. It ties on the cylinder.

**Planes: a near-wall defect.** On the planes D5 overestimates the displacement by 1-3.5% of d.
On plane_translate at h 4, lag 1:
- patches whose centre lies 3-5 h from a wall are biased by +0.29 um;
- patches beyond 5 h are within 0.03 um;
- so the defect sits in truncated patches next to walls (and junctions). Review: data and model
  skip the same foot points, and a synthetic truncated fit with random placement is unbiased; in
  the runs both states are biased (a0 +0.25 um, a1 +0.70 um at 3-4 h) and the bias moves with
  the mask edge, so the hard, lattice-tied mask edge breaks the unbiased-sampling argument. It
  also affects the masked network results.

**Networks.**
- The junction mask hurts displacement on bending faces: driven Voronoi 0.31 masked against
  0.092 without. Part of this is the interior-versus-whole-face lesson of D4 and R3, and part is
  the mask-edge bias above.
- It helps on the flat Voronoi at h 2 (0.027 against 0.071).
- D1 stays best on the four grains and the driven Voronoi.

### T1 curvature (`d5_t1.csv`), 1/um at equal coverage

| geometry | h | D5-r6 | D5-r6 no mask | D4 | D3 off 2 h | D3 off 3 h |
|---|---|---|---|---|---|---|
| sphere | 2 | 1.5e-4 | 1.5e-4 | 3.6e-5 | 1.4e-4 | 4.5e-5 |
| cylinder | 2 | 4.3e-4 | 4.0e-4 | 5.9e-5 | 3.7e-4 | 1.1e-4 |
| tricrystal | 2 | 2.4e-3 | 1.7e-3 | 2.2e-4 | 4.1e-5 | 2.8e-4 |
| four grains | 2 | 1.8e-3 | 1.2e-3 | 2.3e-4 | 1.3e-4 | 2.3e-4 |
| Voronoi | 2 | 2.6e-3 | 1.5e-3 | 4.9e-4 | 2.9e-4 | 3.1e-4 |
| driven Voronoi | 4 | 3.8e-3 | 1.2e-3 | 3.3e-3 | 2.0e-3 | 2.7e-3 |
| driven Voronoi | 2 | 2.7e-3 | 9.9e-4 | 1.6e-3 | 1.2e-3 | 1.6e-3 |

D5's masked curvature is worse than its unmasked one on every network. Without the mask it has
the lowest RMS on the driven Voronoi at both spacings. That is a single bed, flagged as such.

## Method (`python/ggm/motion/direct_d5.py`)

**Patches and frame.**
- The face's boundary points (voxel-face midpoints between i and j) are thinned to centres at
  spacing rho/2.
- Each centre is moved by a seeded uniform sub-voxel jitter. Without it the patch region is
  anchored to the lattice and the plane's kappa is biased by 0.01 per um at rho = 4 h.
- The frame comes from the PCA of the boundary points within rho, with n from i to j.

**Height model.** F = z - a - b.u - u^T C u / 2 - (tr C / 4)(z - a)^2 ("osc"), exact for a sphere
of any radius.

**Fit by volume (moment) matching.** Weights psi_k(u) w(u) omega(z - f0):
- psi = 1, u, quadratic terms;
- w = (1 - u^2/rho^2)^2;
- omega is a cos^2 taper of half-width 3 h.

The lattice sums of psi w omega (y - 1/2) are matched to their integrals under the model:
6 equations, Newton.
- A lattice sum is an unbiased sampler under random placement. On a rotated-lattice sphere patch
  the mean kappa ratio was 1.01 +- 0.03.
- The plan's likelihood route, probit least squares with a fixed width, is biased on curved
  faces: kappa 4% low at s = 0.29 h to 40% low at s = 1 h, on a sphere of R = 15 h with
  rho = 4 h, even for exactly labelled random points. It is kept as `method="ls"` only to
  document this.

**Displacement.** Each state-0 patch is refitted to the state-1 labels in the same frame,
starting from a count-based shift; d = a1 - a0.

**Error bars.**
- Per patch: 1/12 voxel^2 of count per boundary crossing, through the inverse Jacobian; delta
  method for kappa.
- Per face: sum A_c^2 var_c / (sum A_c)^2 plus a coverage term (1 - c) sd_w(patches), where c
  is the kept fraction of the face's cell area.
- The between-patch standard error is a second error bar.

**Junctions.**
- Band voxels whose foot point lies within 3 h of a third label (or the volume edge) are
  dropped, and the model integral skips the same foot points.
- Patches need their centre at least 3 h clear.
- An exact shortcut skips the tree queries when no foot point is near a third label. Output is
  identical, checked on a tricrystal state.

**Settings.** They were fixed before scoring from a pilot on a sphere of R = 30 um, not a scored
bed, over 6 placements. Face kappa relative RMS was:
- rho = 6 h, spacing rho/2: 0.30% (h 2) and 0.46% (h 4);
- rho = 4 h, spacing rho/2: 1.6% and 1.8%;
- spacing rho: 2.0% and 1.3%.

The network geometries ran D5-r6 and D5-r6-nomask only, for compute.

## Cost (`d5_cost.csv`; wall times from stdout, 3 cores)

| piece | D5-r6 | D4 |
|---|---|---|
| per T0 volume | 20-40 s | 1-3 s |
| T1 Voronoi at h 2, 6 states | 662 s | 55 s |

D5 costs 12 to 20 times D4 per volume. D3 and D1 cost less than D4.

Study wall times: A 253 s, B 843 s, C (sphere, cylinder, tricrystal) 827 s, C (networks) 1657 s.
On top of these, two aborted network runs took about 17 minutes: one was killed for time, one
crashed on an empty patch in the shortcut, which is now guarded.

## Reproduce

```bash
uv run --group dev python -W ignore scripts/boundary_motion/t0/run_bed.py --out runs/t0 \
    --results runs/t0/results
uv run --group dev python -W ignore scripts/boundary_motion/t1/run_t1.py --out runs/t1 \
    --results runs/t1/results
uv run --group dev python -W ignore scripts/boundary_motion/t1v/run_t1v.py --out runs/t1v \
    --only driven --jobs 1 --results runs/t1v/results
D5="uv run --group dev python -W ignore scripts/boundary_motion/d5/run_d5.py --out runs/d5"
$D5 --parts A --results runs/d5/res
$D5 --parts B --results runs/d5/res
$D5 --parts C --geoms sphere,cylinder,tricrystal --results runs/d5/res
$D5 --parts C --geoms four_grains,voronoi,voronoi_driven --d5-arms D5-r6,D5-r6-nomask \
    --results runs/d5/res
$D5 --parts none            # writes docs/boundary_motion/results/d5_*
uv run --group dev pytest -q tests     # 136 tests on the track branch
```

An analysis-only rerun reproduced every committed result file byte for byte. A full recompute
was not rerun for time. The placements are D4's, so the D4 rows can be checked against
`d4_*.csv`.

## Built

| piece | where |
|---|---|
| estimator | `python/ggm/motion/direct_d5.py` |
| study | `scripts/boundary_motion/d5/run_d5.py` |
| tests (6) | `tests/motion/test_direct_d5.py` |
| results | `results/d5_analytic.csv`, `d5_flows.csv`, `d5_t1.csv`, `d5_calibration.csv`, `d5_cost.csv`, `d5_gate.json`, `d5_study.png` |

No shared module was edited. DECISIONS.md gains rows N82 to N84.

## Open items

- **Fixes not applied.** Choose patch centres in random order (direct_d5.py ~line 153) and use a
  smooth taper for the mask or require the whole disc clear (~lines 528-540, 610). Not applied,
  because even with them D5 stays behind D4 and costs 12 to 20 times more (D-N86).
- **Group-dependent calibration.** A per-group factor, or a bias term in sigma, is needed before
  the error bars can be used on their own.
- **Cost.** The quantisation-model error bar and the u-grid integral dominate the run time.
- **Not tested:** label noise, missing voxels, anisotropic voxels. The (a) panel's
  hollow/filled marking of valid rows is rough.
