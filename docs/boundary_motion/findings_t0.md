# T0 findings: analytic bed

Date 2026-11-30. Branch `feature/boundary-motion-t0`. Gate: G1 to G6 and the record checks
(REC) all pass. Decisions D-20261130-N27 to N29.

![T0 bed checks](results/t0_bed.png)

Reproduce (about 41 s on the Mac, of which 15 s writing the bed; 53 tests in 1.8 s):

```bash
uv run --group dev python -W ignore scripts/boundary_motion/t0/run_bed.py --out runs/t0
uv run --group dev pytest -q tests
```

The script writes the bed under `runs/t0/gt/<name>/` (122 MB, not committed; PLAN.md step 3
says `runs/t0/<name>/`, the extra `gt/` keeps the bed apart from the evaluator output in
`runs/t0/`) and the slim results `results/t0_checks.csv` (every check, one row per quantity
and state), `results/t0_d1.csv`, `results/t0_gate.json` and the plot. Two runs give
byte-identical CSV, JSON and PNG files.

## Gate

Worst value over every state that carries the quantity (`results/t0_checks.csv`):

| clause | criterion | worst result | pass |
|---|---|---|---|
| G1 area | fine-mesh area within 0.1% of closed form, 23 states | 8.56e-5 (sphere_shrink s4, R 20 um) | yes |
| G1 volume | closed shapes, 7 states | 1.54e-4 (sphere_shrink s4) | yes |
| G2 kappa | area-weighted relative RMS at most 1% | 7.85e-6 (torus); saddle 6.44e-6 of max abs kappa; sphere, cylinder about 1e-12 (exact by construction, see G2 note) | yes |
| G2 kappa, mesh normal | the same with the mesh's own vertex normal | torus 7.85e-6, saddle 6.44e-6, sphere 1.6e-9 to 1.1e-8, cylinder 2.7e-12 | yes |
| G2 sign | no sign flips where abs kappa > 5% of max abs kappa | 0 flips in 14 curved meshes | yes |
| G2 planes | (no scale) max abs cotangent kappa | 1.62e-12 per um | yes |
| G3 order | log-log slope of residual over delta = interval/10 to /300 | slope 2.003 to 2.011 (sphere, cylinder) | yes |
| G3 size | residual below 1% of abs(v) delta at delta = interval/100 | 1.99e-3 (sphere_shrink s4) | yes |
| G3 planes | translating and static plane | exact, 1.0e-13 um | yes |
| G4 | radius from voxel volume at h = 4 um, 8 placements, within 1% | sphere 0.12%, torus tube 0.23%, cylinder 0.61% | yes |
| G5 | voxel volume error falls at least first order over h = 4, 2, 1 um | slopes: sphere 1.84, cylinder 1.96, torus 2.72 | yes |
| G6 | bed, checks, D1 plus evaluator under a minute | about 41 s | yes |
| REC displacement | stored face and triangle displacement against the stored specs and R(t) - R(t - dt) or c dt, 18 flow states | 3.1e-14 um (plane_translate); NaN at every s0 | yes |
| REC volume rate | inside-grain rate against area * v and against dV/dt of the closed form, 23 states | 0 and 2.6e-10 (sphere_shrink s4); static shapes 0 | yes |
| REC face kappa | face-mean kappa against area-weighted mean of per-triangle kappa, 23 states | torus 6.0e-6, saddle 1.1e-6 of max abs kappa; others 2e-16 or 0 | yes |

## D1 pass over the flows

From `results/t0_d1.csv`: 8 random sub-voxel placements per spacing, all consecutive state
pairs, 95% bootstrap intervals. "L1area" divides the naive voxel-face area by the exact mean
of abs(n_z) + abs(n_y) + abs(n_x) over the truth mesh (D-N21): 3/2 for the sphere, 4/pi for
the cylinder, 1.631 for the plane.

| flow | true d (um, mean) | estimator | h (um) | bias (um) | RMS (um) | surface mean / p95 (um) |
|---|---|---|---|---|---|---|
| sphere_shrink | -5.10 | D1-naive | 4 | +1.578 [1.498, 1.688] | 1.605 | 0.668 / 1.552 |
| sphere_shrink | -5.10 | D1-L1area | 4 | +0.012 [-0.003, 0.028] | 0.050 [0.039, 0.061] | |
| sphere_shrink | -5.10 | D1-L1area | 2 | +0.019 [0.013, 0.027] | 0.030 [0.022, 0.039] | 0.333 / 0.774 |
| cylinder_shrink | -5.10 | D1-naive | 4 | +1.058 [0.992, 1.138] | 1.085 | 0.776 / 1.717 |
| cylinder_shrink | -5.10 | D1-L1area | 4 | +0.012 [-0.033, 0.057] | 0.144 [0.109, 0.178] | |
| cylinder_shrink | -5.10 | D1-L1area | 2 | +0.002 [-0.017, 0.023] | 0.061 [0.047, 0.074] | 0.390 / 0.853 |
| plane_translate | +4.00 | D1-naive | 4 | -1.511 [-1.512, -1.511] | 1.511 | 0.615 / 1.437 |
| plane_translate | +4.00 | D1-L1area | 4 | +0.059 [0.058, 0.059] | 0.059 | |
| plane_translate | +4.00 | D1-L1area | 2 | +0.029 [0.027, 0.031] | 0.029 | 0.307 / 0.719 |
| plane_static | 0 | both | 4, 2 | 0 (noise floor 0) | 0 | 0.615 / 1.440 at h = 4 |

- **What is checked.** Mesh area and volume against closed forms (G1); discrete curvature of
  the mesh against the stored per-triangle kappa (G2); stored velocities against the exact
  evolution (G3); the label field the virtual experiment samples against closed-form
  volumes (G4, G5); and (REC) the stored face displacement on every flow state against the
  change of the stored specs and against R(t) - R(t - dt) (c dt for planes), the grain
  volume rate against area * v and against the time derivative of the closed-form volume,
  and the face-mean kappa (the saddle's by quadrature) against the area-weighted mean of the
  per-triangle kappa on the fine mesh. Not checked independently: stored face area and
  grain volumes beyond G1 (both are the closed forms G1 compares the mesh with), the plane
  normal and M, gamma (written from the spec). Tests
  also check every shape's normal and kappa against finite differences of its distance
  field. REC's area * v and displacement-from-flow comparisons repeat the bed writer's own
  formula; the spec-difference and dV/dt routes are the independent ones.
- **Mesh diagonals matter for G2.** With alternating diagonals (valence 4 and 8) the saddle's
  cotangent curvature carried a 2% (axis-aligned) to 33% (rotated 29 degrees) error that did
  not shrink with refinement; one diagonal direction (valence 6) brings it to 6e-6 and makes
  it converge second order (D-N28). The torus agrees to 8e-6.
- **G2 note: sphere and cylinder are exact by construction.** Geodesic-sphere vertices lie
  on the sphere and its triangles are non-obtuse, so the mixed area is the Voronoi area and
  (Delta x) . n with the radial normal is -2/R identically; the cylinder's uniform grid
  gives -1/R identically. Their G2 (about 1e-12) only confirms R and the sign; the torus and
  saddle carry the test. With the mesh's own vertex normal (area-weighted triangle normals,
  `meshgeom.vertex_normals`) instead of the analytic one, G2 is sphere 1.6e-9 to 1.1e-8,
  cylinder 2.7e-12, torus 7.85e-6, saddle 6.44e-6 and planes 1.6e-12 per um, so the result
  does not depend on the analytic normal. (A reviewer measured torus 6.2e-5 with another
  vertex-normal construction; ours is the one in the CSV.)
- **G3 residuals are second order** (slope 2.00 to 2.01) because a constant-velocity step
  misses only the curvature of R(t); the worst ratio, 0.2% at delta = interval/100, is the
  last sphere state (R = 20 um) where v changes fastest. Sphere and cylinder give identical
  ratios by construction: both equal M gamma delta / R^2 with the bed's M gamma.
- **D1 on the flows.** Naive area reproduces the analytic biases (sphere rel. bias +0.330
  for 1/3; cylinder +0.213 for 1 - pi/4 = 0.215; plane -0.378). With the exact L1 factor the
  RMS error halves from h = 4 to 2 um for cylinder (disjoint intervals) and plane, and falls
  0.050 to 0.030 um for the sphere. What remains is analytic: on the sphere, swept volume
  over the mean of the two areas is not the radius change for these 4 to 6 um steps (+0.01
  to +0.02 um); on the plane, the centre lattice covers the box only to h/2 from its walls,
  so the naive face count misses a rim, 1.3% of the area at h = 4 um in a 160 um box, halving
  with h or with twice the box (checked: 1.31%, 0.64%, 0.65%, 0.32%). Estimators scored on
  clipped open surfaces will see that rim; the sphere does not.

## Bed

All states in a 160 um box (40^3 voxels at 4 um), mesh spacing 0.4 um (h/10; grid diagonals
are longer, so mean edges are 0.39 to 0.49 um), time unit "interval", M gamma set so the
first interval moves 4 um (over the curvature flows the stored velocity gives v dt / h =
0.95 to 1.94 and the stored displacement d / h = 1.0 to 1.66; the moving plane 1.0).

| bed | spec | states | triangles |
|---|---|---|---|
| sphere | R 40 um, grain 1 in 2 | 1 | 292,820 |
| cylinder | R 40 um, axis x through the box | 1 | 503,200 |
| plane | normal (0.8, 0.5, 0.33) in (z, y, x) | 1 | 461,408 |
| torus | R 40, r 16 um, axis tilted, grain 2 in 1 (face normal points into the tube) | 1 | 443,520 |
| saddle | z' = (x'^2 - y'^2)/(2 a), a 120 um, frame rotated 0.5 rad about z | 1 | 320,000 |
| sphere_shrink | R^2 = R0^2 - 4 M gamma t: R 40, 36, 31.50, 26.23, 19.60 um | 5 | 293k to 72k |
| cylinder_shrink | R^2 = R0^2 - 2 M gamma t: same radii | 5 | 503k to 246k |
| plane_translate | c = 4 um per interval | 5 | about 460k |
| plane_static | c = 0 | 3 | 461,408 |

Each state carries face area, mean velocity, mean kappa, displacement since the previous
state, M and gamma for the curvature flows (gamma = 1, M = M gamma), the plane normal for
planes, grain volumes and rates in the box, and per-triangle kappa, velocity and
displacement. Per-triangle kappa is exact at a surface point near the centroid (the
centroid is off the surface): the closest surface point of the centroid for the torus, its
vertical projection along the saddle axis for the saddle; sphere, cylinder and plane have
constant kappa.

## Built

| piece | where |
|---|---|
| cylinder, torus, saddle specs; `Shape` per type (inside, normal, kappa, distance, area, volume, mesh); `surface_distance` | `analytic.py` |
| subdivision, geodesic sphere, grid and polygon meshes, cotangent curvature, vertex normals, area, volume | `meshgeom.py` |
| `shape_state`, flows, bed writer, checks G1 to G5 and REC | `t0.py` |
| evaluator takes analytic distances from `analytic.surface_distance` (sphere, plane unchanged) | `evaluate.py` |
| bed, checks, D1 pass, results and plot | `scripts/boundary_motion/t0/run_bed.py` |
| tests (24 new) | `tests/motion/test_t0.py`, `tests/motion/test_meshgeom.py` |

The stop rule was not needed: saddle and torus meet G2 at 0.4 um in under a second each.

## Open

- Torus and saddle are static only (no closed-form flow); the T1 front tracker covers
  moving non-spherical shapes.
- G3 is vacuous for the static plane (v = 0); its D1 noise floor is exactly 0 without
  corruptions, as expected.
- The plane's 1.3% rim deficit is a property of D1 on clipped surfaces, not of the bed; D2
  and later estimators should be scored with it in mind (or on closed shapes).

## Facts for shmem

- GrainGrowth boundary motion T0: analytic bed passes G1-G6; cotangent kappa matches
  recorded kappa to 8e-6 (torus), 6e-6 of max (saddle), G3 residual second order, bed plus
  checks plus D1 run in about 41 s.
- GrainGrowth boundary motion T0: grid meshes need one diagonal direction (valence 6); with
  alternating diagonals the saddle's cotangent curvature error stayed at 2% to 33% under
  refinement (D-20261130-N28).
- GrainGrowth boundary motion T0: D1 with exact L1 area factor halves its RMS from h 4 to
  2 um; on the clipped plane it keeps a +1.5% bias because the centre lattice misses a
  half-voxel rim at the box walls (1.3% of area at h 4 um, 160 um box).
