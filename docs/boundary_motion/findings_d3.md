# D3 findings: integral-invariant curvature

Branch `feature/boundary-motion-d3`. Gate: every clause of the PLAN.md D3 judging rule passes.
Decisions D-20261130-N47 to N50, and N52 (best-r validity after review).

![D3 error study](results/d3_study.png)

Panels, top row: relative face RMS against r/h for the sphere and the tilted cylinder at
h = 2 um (solid plain, dashed off); plain-arm face bias over kappa against h/r with the fitted
voxel law c_vox (h/r)^2. Bottom row: per-point noise on the R = 80 um sphere with the expected
8 (h / sqrt 24) / r^2; truncation bias of the exact surface against r/R; face RMS on the T1
geometries at h = 2 um.

Reproduce (about 150 to 170 s for the study and 60 s for the T1 bed, at most 3 threads):

```bash
uv run --group dev python -W ignore scripts/boundary_motion/t1/run_t1.py --out runs/t1 \
    --only sphere,cylinder,tricrystal,four_grains,voronoi --results runs/t1/results
uv run --group dev python -W ignore scripts/boundary_motion/d3/run_d3.py --out runs/d3 \
    --t1 runs/t1                      # --results <dir> to write elsewhere
uv run --group dev pytest -q tests    # 86 tests on the track branch
```

Two runs give byte-identical CSV, JSON and PNG files.

## Method

The estimator is `python/ggm/motion/direct_d3.py`. For a ball B(p, r) centred on the boundary,
V_i(r) = (2 pi/3) r^3 + (pi/8) kappa r^4 + O(r^6), with kappa = k1 + k2 in the D-N23 convention.
The D-N23 formula, with its minus sign, is the same law written for the j-side volume. Without
a third grain this gives kappa = 4 (V_i - V_j) / (pi r^4). The r^5 term vanishes: terms of
the height function that are odd in the tangent coordinates integrate to zero over the disc.
For a sphere the expansion is exact (the lens volume has only two terms).

- **Points.** Midpoints of voxel faces between a voxel of i and a voxel of j, so the labels
  alone give them. Each voxel counts as a full cube of its label.
- **Ball volume.** Exact sub-voxel cube weights: exact along one axis, a 32 x 32 midpoint rule
  across it. The ball volume is right to 2e-4. Weights are computed once per voxel-face axis
  and radius. One gather of neighbour labels serves all radii (a matrix product).
- **Junctions and walls.** A point whose ball holds any third label is left out of the face
  mean. That label can be another grain, label 0, or outside the volume.
- **Face mean.** Weight per point 1/abs(n)_1, the true area a voxel face stands for. The normal
  n comes from the ball's first moment.
- **Arms.**
  - `plain`: kappa(r).
  - `rich`: Richardson in r^2, (4 kappa(r) - kappa(2 r)) / 3.
  - `off`: two radii r and 2 r solve, per point, D = -pi r^2 delta + (pi/8) kappa r^4 for the
    point's offset delta and for kappa.
- **Truncation reference.** `continuum_kappa` gives kappa(r) for the exact surface at an exact
  point: a disc integral of the clipped height function, which bisection finds. It
  reproduces the sphere to 1e-4.

Beds: the analytic beds have 4 random sub-voxel placements at each of h = 4 and 2 um, with
r/h = 1.5, 2, 3, 4, 6 and 8.

- Sphere and tilted cylinder: R = 10, 20, 40 and 80 um.
- Cylinder along a box axis: the T0 orientation, same R.
- Torus: tube 16 and 32 um.
- Saddle: a = 120 and 90 um.
- Inclined plane.

On top of these come the T1 geometries: states s0 and s5, each with 3 random grid origins. "R/h"
means radius over h; for the torus R is the tube radius. Errors are scored two ways:

- **Evaluator (official).** The I0 evaluator against the stored face kappa, with bootstrap
  intervals over placements (and faces).
- **Matched.** The same weighted mean of the exact local kappa, taken at the same valid
  points (D-N49).

## Gate

| clause | result | pass |
|---|---|---|
| face curvature error (bias, RMS, relative, 95% intervals) over R/h and r/h | `d3_analytic.csv`: 12 beds x 2 h x 6 r x 3 arms, 4 placements; `d3_t1.csv`: 5 geometries x 2 h, 3 placements x 2 states | yes |
| measured scaling against the analytic expectation | table below (`d3_scaling.csv`, `d3_bias_model.csv`, `d3_truncation.csv`) | yes |
| best r per R/h named | table below (`d3_best_r.csv`) | yes |
| under 30 minutes | study 150 to 170 s plus T1 bed 60 s | yes |

## Error terms: measured against expected

| term | expectation | measured |
|---|---|---|
| truncation bias (exact surface) | O(r^2), 0 for a sphere | sphere below 2e-4 (quadrature level) up to r = R; cylinder +0.021 (r/R)^2 relative, abs(kappa) high; torus c_tr 0.015 |
| plain voxel bias | mean offset of the points, which is O(h^2 kappa), gives 8 delta / r^2, so a relative bias c (h/r)^2 | c_vox: sphere +0.116, tilted cylinder +0.123, torus +0.146; fit residual 0.0016 to 0.003. Slope against r: -1.69 to -1.91 on the sphere, -0.75 to -1.75 on the tilted cylinder (expected -2). Slope against h at fixed r: 1.61 to 1.96 on the sphere, 1.09 to 2.29 on the tilted cylinder (expected 2). The cylinder's matched bias still contains truncation, which bends its slopes |
| box-axis cylinder | none clean (2D digitisation) | c_vox -0.033, residual 0.012, as large as the bias itself |
| off arm bias | truncation times about 5 (t(r) and t(2 r) combined), no voxel term | after removing truncation: sphere 5.8e-4, tilted cylinder 3.5e-4, torus 1.0e-3 relative RMS |
| plain per-point noise | 8 sigma_delta / r^2 with sigma_delta = h / sqrt 24 (isotropic normals), so h / r^2 | slope against r: -1.94 to -2.05 (sphere), -1.96 to -2.0 (tilted cylinder), -1.77 to -1.83 (box-axis cylinder). Slope against h: 0.88 to 0.98. Magnitude within 10% of the formula (panel d) |
| off per-point noise | offset removed; the staircase residual in the ball is about h^2 r, so h^2 / r^3 | slope against r: -2.60 to -2.97 (sphere), -2.85 to -3.04 (tilted cylinder), -2.37 to -2.47 (box-axis cylinder). Slope against h: 1.76 to 1.92 (sphere), 2.02 (tilted cylinder), 1.27 to 1.43 (box-axis cylinder) |
| face-level noise (spread over placements) | if patches of area pi r^2 were independent: sigma_p sqrt(pi r^2 / A) | 1e-6 to 2e-4 per um, about 100 times below that model. The point offsets cancel over a face, so on single faces the error is bias, not noise |

The plain arm therefore trades a voxel bias c_vox (h/r)^2 against truncation c_tr (r/R)^2.
Its optimum is r* = (c_vox/c_tr)^(1/4) sqrt(h R), which is about 1.5 sqrt(h R) (tilted cylinder
1.55, torus 1.75). The off arm removes the voxel term. A sphere has no truncation term, so for a
sphere plain improves monotonically up to the largest r tested.

## Face error by bed (matched; abs(kappa)-relative RMS)

The CSV holds 95% intervals for the evaluator columns only, not for these matched values.

| bed | R/h | plain r = 3 h | plain r = 8 h | off r = 2 h | off r = 3 h | off r = 4 h |
|---|---|---|---|---|---|---|
| sphere R 10, h 4 | 2.5 | 3.3% | 21.6% | 1.6% | 7.1% | 29.6% |
| sphere R 20, h 4 | 5 | 1.6% | 0.35% | 0.61% | 0.27% | 0.23% |
| sphere R 40, h 4 | 10 | 1.26% | 0.16% | 0.24% | 0.041% | 0.047% |
| sphere R 40, h 2 | 20 | 1.14% | 0.19% | 0.26% | 0.079% | 0.034% |
| sphere R 80, h 2 | 40 | 1.05% | 0.18% | 0.21% | 0.079% | 0.031% |
| tilted cylinder R 20, h 4 | 5 | 2.8% | 7.2% | 2.0% | 4.5% | 8.7% |
| tilted cylinder R 40, h 4 | 10 | 1.9% | 1.6% | 0.43% | 0.99% | 1.8% |
| tilted cylinder R 40, h 2 | 20 | 1.8% | 0.51% | 0.15% | 0.29% | 0.44% |
| tilted cylinder R 80, h 2 | 40 | 0.89% | 0.22% | 0.21% | 0.064% | 0.13% |
| torus tube 16, h 4 | 4 | 3.3% | 12.9% | 3.2% | 6.8% | 16.0% |
| torus tube 16, h 2 | 8 | 2.1% | 2.3% | 1.15% | 1.49% | 2.5% |
| torus tube 32, h 2 | 16 | 1.20% | 0.64% | 0.38% | 0.38% | 0.59% |
| saddle a 120, h 2 (of RMS kappa) | 60 | 8.6% | 5.3% | 5.4% | 2.4% | 2.7% |
| plane, h 2 (absolute, 1/um) | flat | 1.6e-4 | 2.9e-5 | 4.7e-5 | 2.2e-5 | 1.9e-5 |

Where rows differ only in h at the same R/h (sphere 40 um at 4 um against 20 um at 2 um), they
agree, so the error depends on R/h and r/h only.

- **Saddle.** The saddle's face-mean kappa is nearly zero (-7e-4 per um). Its errors are
  absolute, 2e-5 to 1e-4 per um. Its official evaluator truth averages over the whole box,
  which the valid points do not cover (30% to 84% valid).
- **Open surfaces.** For the plane, cylinders and saddle, 50% to 95% of points are valid,
  depending on r: points within r (off: 2 r) of a box wall are dropped.

## Best r per R/h

Criterion: quadratic mean of the matched relative RMS over sphere, tilted cylinder and torus at
each R/h (both spacings pooled).

| R/h | beds | best arm, r | relative RMS |
|---|---|---|---|
| 2.5 | sphere 10, tilted cylinder 10 (h 4) | rich, 3 h | 4.2% |
| 4 | torus 16 (h 4) | rich, 4 h | 0.34% |
| 5 | sphere and tilted cylinder 10 and 20 | rich, 4 h | 1.3% |
| 8 | torus 16 (h 2), torus 32 (h 4) | off, 2 h | 1.06% |
| 10 | sphere and tilted cylinder 20 and 40 | off, 2 h | 0.37% |
| 16 | torus 32 (h 2) | off, 3 h | 0.38% |
| 20 | sphere and tilted cylinder 40 and 80 | off, 3 h | 0.19% |
| 40 | sphere and tilted cylinder 80 (h 2) | off, 3 h | 0.073% |

Rule (D-N50, D-N52): use the off arm with r = 2 h for R/h of about 8 to 10, and r = 3 h from
R/h of about 16 upward. Below R/h = 5 no arm is reliable. The rows for R/h 2.5, 4 and 5 are
flukes outside the expansion's range: rich at 3 to 4 h uses a 2 r ball at or beyond R (torus
tube 16 at h 4: 2 r = 32 um; its 0.34% sits between 2.4% at 3 h and 4.5% at 2 h), so they
should not be read as a recommendation; only balls with 2 r <= R are valid (D-N52). With the plain
arm, use r near 1.5 sqrt(h R), capped at about R/2.

## T1 geometries (`d3_t1.csv`; evaluator over faces x 2 states x 3 placements)

| geometry | RMS kappa (1/um) | h | plain r = 3 h | plain r = 6 h | off r = 2 h | off r = 3 h | off r = 4 h | off coverage at 4 h |
|---|---|---|---|---|---|---|---|---|
| sphere | 0.031 | 4 | 4.5e-4 | 1.4e-4 | 1.5e-4 | 4.2e-5 | 2.1e-5 | 100% |
| sphere | 0.031 | 2 | 4.9e-4 | 1.7e-4 | 1.6e-4 | 6.1e-5 | 3.1e-5 | 100% |
| cylinder | 0.015 | 2 | 3.5e-4 | 9.0e-5 | 6.4e-5 | 1.6e-5 | 3.4e-5 | 100% |
| tricrystal | 0.0032 | 4 | 1.2e-3 | 7.2e-4 | 7.5e-4 | 6.0e-4 | 3.7e-4 | 100% |
| tricrystal | 0.0032 | 2 | 7.5e-4 | 9.9e-4 | 3.5e-4 | 8.3e-4 | 4.0e-4 | 100% |
| four grains | 0.0006 | 2 | 3.4e-4 | 2.4e-4 | 2.4e-4 | 2.8e-4 | 3.6e-4 | 100% |
| Voronoi (flat faces) | 0 | 4 | 2.0e-3 | 1.8e-3 | 1.6e-3 | 4.5e-4 | 3.3e-4 | 61% |
| Voronoi (flat faces) | 0 | 2 | 6.5e-4 | 5.4e-4 | 3.3e-4 | 2.8e-4 | 2.4e-4 | 94% |

- **Closed shapes.** On the T1 sphere and cylinder, the off arm at 3 to 4 h is 0.1% to 0.2% of
  kappa, the same as on the analytic bed.
- **Junction geometries.** Face RMS has a floor of 2e-4 to 4e-4 per um. It barely falls with r
  or h, and it is not resolved against the four-grain faces' own kappa (6e-4 per um).
- **Why the floor.** Dropping junction points makes the estimate a mean over the face interior,
  while the truth is a mean over the whole face (patch RMS against the nearest triangle is
  lower: off 1e-3 to 3e-3 per um per point). Small faces also carry few points.
- **Coverage.** The off arm needs a 2 r ball free of a third grain, so on the Voronoi cluster
  at h = 4 um it scores only 61% of faces at r = 4 h (82% at 3 h).

## Open items for R1

- Head-to-head with mesh Monge-patch curvature (D-N38), on the same beds and metrics. Use the
  off arm at r = 2 to 3 h, and score with the matched truth as well as the evaluator.
- Junction faces need either a junction-aware estimator (for example an extrapolated or
  partial-ball formula) or a truth restricted to the region the estimator sees. The current
  floor of 2e-4 to 4e-4 per um is a scoring and coverage question as much as an estimator one.
- Not tested: corruptions (label noise, layer shifts) and anisotropic voxels; D3 assumes cubic
  voxels.
- Box-axis surfaces (2D digitisation) have a placement-dependent voxel bias. Real grain faces
  are generic, but planar faces near lattice planes may behave like the box-axis cylinder.

## Built

| piece | where |
|---|---|
| ball weights, boundary points, ball volumes, three arms, face means, estimator output, continuum truncation | `python/ggm/motion/direct_d3.py` |
| study (analytic sweep, truncation, T1, scaling, bias model, best r, plot) | `scripts/boundary_motion/d3/run_d3.py` |
| tests (9) | `tests/motion/test_direct_d3.py` |
| results | `results/d3_analytic.csv`, `d3_t1.csv`, `d3_truncation.csv`, `d3_scaling.csv`, `d3_bias_model.csv`, `d3_best_r.csv`, `d3_gate.json`, `d3_study.png` |

No shared module was edited.
