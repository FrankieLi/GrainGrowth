# R3 findings: junction estimators and junction-aware face means

Branch `feature/boundary-motion-r3`. Every clause of the PLAN.md R3 judging rule has numbers, and
the gate reads as passed. Decisions D-20261130-N76 to N79 and N80 (review fixes, which
qualify N77 to N79).

![R3 study](results/r3_study.png)

**Panels (a, b): triple-line position.** Mean distance from the estimated line (resampled every
0.25 h) to the truth line of the same three grains, per case and arm, at h = 4 and 2 um. Bars
are 95% intervals: bootstrap over (placement, state), then points.

**Panels (c, d): triple-line velocity.** Mean error of the perpendicular velocity in um per
interval. Truth is the interval velocity of the truth lines, found by the same matching.

**Panels (e, f): face means.** Face RMS of curvature (D3, D4, mesh) and displacement (D4, mesh)
for each face-mean variant. Each dot is one case: four grains, Voronoi or driven Voronoi.

Reproduce (beds 1 minute; study 9 minutes on 3 cores, peak 1.6 GB per worker; analysis about
1.5 minutes; 121 tests in 18 s):

```bash
uv run --group dev python -W ignore scripts/boundary_motion/r3/beds_r3.py --out runs/r3/beds
uv run --group dev python -W ignore scripts/boundary_motion/r3/run_r3.py --out runs/r3
uv run --group dev pytest -q tests
```

The study writes `runs/r3/tasks/*.npz` (per-point errors, not committed). In
`docs/boundary_motion/results` (`--results` moves them) it writes:

- `r3_junctions.csv`: case x h x arm. Columns: position, velocity, quadruple-point position
  and velocity (mean, p95, intervals), coverage, Frechet, and the evaluator's own numbers.
- `r3_best.csv`: best arm per case, h and quantity, against the runner-up. Paired bootstrap
  over (placement, state) means.
- `r3_lines.csv`: per-line Frechet summary.
- `r3_wedge_bias.csv`: A3b model bias on the exact surface.
- `r3_facemeans.csv`, `r3_floor.csv`
- `r3_gate.json`

`--reanalyse` redoes the tables, plot and gate from `runs/r3/tasks`. Two reanalyses gave
byte-identical files, and so did a rerun of two tasks (driven Voronoi, four grains, h 4,
seed 1).

## Method

Library: `python/ggm/motion/junctions.py`. Every arm uses the measured labels only.

**Arms.**

- **vox-raw:** for every 2 x 2 square of voxel centres, perpendicular to each axis in turn,
  that holds exactly three grains and no label 0, its centre. Quadruple candidates are the
  centres of 2 x 2 x 2 cubes holding four grains.
- **vox-smooth** (the voxel arm): vox-raw points grouped by grain triple, ordered along the
  first principal axis (components linked within 4 h), then smoothed by a local-linear
  Gaussian-kernel fit. Bandwidth 2 h, sampled every h/2.
- **mesh-raw** (A3a): the vertices of the mesher's feature edges (`xdm_mesh`,
  `Detect_features_in_image`, protected). Each edge is assigned to the three grains of the
  surface triangles around it. Mesher sizes are scaled with h: the production arm at h 4, the
  R1 "prodh" arm at h 2.
- **mesh-smooth** (A3c on the mesh): mesh-raw vertices, smoothed like vox-smooth.
- **wedge120** (A3b): stations every h along the smoothed line of the same family. At each
  station, the boundary points of the line's three faces are taken in a slab of half-width h
  across the line, between 1 h and 4 h from it. For the vox family these are voxel-face
  midpoints; for the mesh family, mesh vertices. Three arcs are fitted from a common apex at
  120 degrees to each other (apex, one rotation, a curvature per arc). The apices are then
  smoothed like vox-smooth.
- **wedgefree:** the same wedge fit with the three directions free. It is the control for the
  120-degree constraint.

**Quadruple points.** Raw arms take the mean of the candidates. The other arms take the
least-squares point closest to the end tangents of the triple lines of that quadruple,
regularised towards the candidate.

**Velocity.** Each point of a line at state k is matched to the closest point of the same line
at state k-1. The tangential part is removed. Points that match an end of the earlier line are
dropped. Quadruple-point velocity is the secant.

**Scoring.** Points within 1.5 h of the box walls are not scored. The evaluator's own position
and velocity numbers (all points, against the tracker's instantaneous velocity) are kept as
columns `eval_*`.

**Beds.** Five cases, each 6 states in a 256 um box (`scripts/boundary_motion/r3/beds_r3.py`):

- T1 tricrystal and the unequal-energy tricrystal ("herring": gamma(1-2) = 1.2, dihedral angles
  126.87, 126.87 and 106.26 degrees).
- T1 four grains (prescribed spatially varying flow).
- T1 Voronoi (prescribed constant speeds, power diagram: junction angles not 120 degrees).
- T1v driven Voronoi (curvature flow plus c_ij, 120-degree junctions).

Placements: 4 at h 4 and 2 at h 2 for every case. All arms see the same volumes.

**Face-mean variants.** Applied per estimator to its per-point values (`face_mean_variants`):

- **interior:** weighted mean over the points the estimator trusts. D3 off r 2 h: no third
  label in the 4 h ball. D4: 3 sigma + B from third grains and walls. Mesh: triangles at least
  2 h from the mesh's triple-line vertices and the grid edge.
- **whole:** mean over all its points of the face.
- **extrap:** a linear field fitted to the interior points in the face's plane, evaluated at
  the area centroid of the whole face.
- **restricted:** the interior mean scored against the truth over only the truth triangles
  within h of the points used.
- **boundary** (mesh only): the face's integrated curvature from its boundary edges alone,
  using the Gauss-Green identity integral kappa n dA = boundary integral of nu ds, exact for
  the dihedral-angle curvature of a mesh.

Estimators: curvature from D3 (off, r = 2 h), D4 (ind corr, sigma 1.5 h) and the mesh (Monge
face3h); displacement from D4 (ind norm, sigma 1 h) and the mesh (ray, backward patches).

Settings fixed beforehand: bandwidth 2 h, wedge 1 h to 4 h, slab 1 h, curved arcs. The wedge
settings come from a one-state pilot on the tricrystal (D-N76). Nothing was tuned on the scored
runs.

## Gate

| clause | result |
|---|---|
| junction position and velocity errors (mean, p95, intervals) on tricrystal, four grains, Voronoi, driven Voronoi at h 4 and 2, plus the unequal-energy tricrystal | 5 cases x 2 h x 8 arms in `r3_junctions.csv`; quadruple points on four grains, Voronoi and driven |
| best arm named per case | `r3_best.csv`, paired bootstrap over (placement, state) group means, best vs runner-up per quantity |
| A3b bias on the unequal-energy tricrystal | exact-surface apex offset 0.63 um (h 4 fit scale) and 0.31 um (h 2); free fit 0.005 and 0.045 um; table below |
| junction-aware face mean's effect on the network floor for D3, D4 and the mesh | `r3_facemeans.csv`, `r3_floor.csv`; tables below |
| under an hour of compute | 9 minutes of tasks on 3 cores, plus 1 minute of beds and 1.5 minutes of analysis |

## Junctions

**Position:** mean distance in um, with the 95% interval and p95.

| case | h | vox-raw | vox-smooth | wedge120-vox | wedgefree-vox | mesh-raw | mesh-smooth | wedge120-mesh | wedgefree-mesh |
|---|---|---|---|---|---|---|---|---|---|
| tricrystal | 4 | 1.78 | 1.78 [1.49, 2.02] | 1.10 [1.01, 1.19] | 1.88 | 1.30 | 1.30 [1.02, 1.59] | **0.96** [0.88, 1.03] | 1.70 |
| tricrystal | 2 | 0.71 | 0.71 | 0.91 | 1.58 | 0.67 | **0.67** [0.62, 0.73] | 0.78 | 1.06 |
| herring | 4 | 1.59 | 1.59 | **0.60** [0.45, 0.76] | 2.60 | 1.32 | 1.32 | 0.66 [0.53, 0.78] | 2.33 |
| herring | 2 | 0.98 | 0.98 | 1.09 | 1.50 | 0.76 | **0.76** [0.70, 0.82] | 0.84 | 1.81 |
| four grains | 4 | 1.38 | 0.85 | **0.56** [0.54, 0.59], p95 1.07 | 0.85 | 0.99 | 0.59 | 0.57 | 0.97 |
| four grains | 2 | 0.72 | 0.42 | 0.32 | 0.49 | 0.55 | 0.33 | **0.31** [0.29, 0.33], p95 0.64 | 0.47 |
| Voronoi | 4 | 1.41 | 0.90 | 1.54 | 0.99 | 1.10 | **0.77** [0.75, 0.79], p95 1.60 | 1.47 | 1.10 |
| Voronoi | 2 | 0.76 | 0.46 | 0.75 | 0.54 | 0.60 | **0.40** [0.40, 0.40], p95 0.84 | 0.71 | 0.59 |
| driven | 4 | 1.32 | 0.82 | 0.74 [0.59, 0.93] | 1.06 | 0.99 | **0.66** [0.63, 0.69], p95 1.37 | 0.74 | 1.09 |
| driven | 2 | 0.72 | 0.43 | 0.39 [0.30, 0.51] | 0.53 | 0.56 | **0.35** [0.33, 0.38], p95 0.75 | 0.38 | 0.55 |

**Velocity:** mean error in um per interval.

| case | h | vox-raw | vox-smooth | wedge120-vox | wedgefree-vox | mesh-raw | mesh-smooth | wedge120-mesh | wedgefree-mesh |
|---|---|---|---|---|---|---|---|---|---|
| four grains | 4 | 1.42 | 0.71 | **0.52** [0.48, 0.56], p95 1.29 | 0.93 | 1.12 | 0.58 | 0.54 | 1.15 |
| four grains | 2 | 0.84 | 0.40 | **0.28** [0.26, 0.31], p95 0.65 | 0.48 | 0.65 | 0.33 | 0.30 | 0.55 |
| Voronoi | 4 | 1.78 | 0.83 | 0.55 | 1.31 | 1.40 | 0.70 | **0.54** [0.53, 0.55], p95 1.20 | 1.49 |
| Voronoi | 2 | 1.06 | 0.42 | **0.30** [0.30, 0.31], p95 0.67 | 0.69 | 0.80 | 0.37 | 0.31 | 0.77 |
| driven | 4 | 1.80 | 0.86 | 0.77 | 1.21 | 1.36 | **0.72** [0.70, 0.75], p95 1.61 | 0.76 | 1.31 |
| driven | 2 | 1.12 | 0.45 | 0.42 | 0.64 | 0.82 | **0.39** [0.37, 0.41], p95 0.87 | 0.41 | 0.69 |

**Quadruple points:** position / velocity, mean in um.

| case | h | vox-smooth | wedge120-vox | mesh-smooth | wedge120-mesh |
|---|---|---|---|---|---|
| four grains | 4 | 1.67 / 1.83 | 1.07 / 1.16 | 1.43 / 1.79 | **1.01 / 1.05** |
| four grains | 2 | 0.76 / 0.86 | 0.59 / 0.66 | 0.68 / 0.69 | **0.51 / 0.61** |
| Voronoi | 4 | **1.39** / 1.49 | 2.33 / 1.09 | 1.48 / 1.59 | 2.37 / **0.97** |
| Voronoi | 2 | **0.77** / 0.94 | 1.16 / 0.68 | 0.80 / 0.91 | 1.19 / **0.65** |
| driven | 4 | 1.22 / 1.61 | 1.17 / 1.47 | 1.17 / 1.53 | **1.09 / 1.40** |
| driven | 2 | 0.69 / 0.84 | 0.61 / 0.73 | 0.66 / 0.83 | **0.57 / 0.65** |

**Best arm per case and quantity** (`r3_best.csv`). "Tie" means the paired interval against the
runner-up contains 0.

| case | h | position | velocity |
|---|---|---|---|
| tricrystal | 4 | wedge120-mesh (best, vs wedge120-vox by 0.14 [0.07, 0.22]) | not meaningful (see below) |
| tricrystal | 2 | mesh-smooth (tie with mesh-raw) | not meaningful |
| herring | 4 | wedge120-vox (tie with wedge120-mesh) | not meaningful |
| herring | 2 | mesh-smooth (tie with mesh-raw) | not meaningful |
| four grains | 4 | wedge120-vox (tie with wedge120-mesh) | wedge120-vox (best, by 0.026 [0.012, 0.039]) |
| four grains | 2 | wedge120-mesh (best, by 0.007 [0.001, 0.014]) | wedge120-vox (best, by 0.021 [0.014, 0.028]) |
| Voronoi | 4 | mesh-smooth (best, vs vox-smooth by 0.12 [0.11, 0.13]) | wedge120-mesh (best, by 0.010 [0.002, 0.018]) |
| Voronoi | 2 | mesh-smooth (best, by 0.060 [0.056, 0.064]) | wedge120-vox (best, by 0.010 [0.006, 0.013]) |
| driven | 4 | mesh-smooth (tie with wedge120-mesh) | mesh-smooth (tie with wedge120-mesh) |
| driven | 2 | mesh-smooth (tie with wedge120-mesh) | mesh-smooth (tie with wedge120-mesh) |

The "best" arm is chosen on the scored data. The paired test against the runner-up says how
firm each choice is; a difference below max(1e-3 um, 1% of the runner-up) counts as a tie. The
intervals resample (placement, state) pairs as if independent, although the six states of one
placement share its staircase, so they understate placement scatter (with 2 placements at h 2,
Voronoi position reads 0.40 [0.40, 0.40]). Wins of 0.007 to 0.010 um (four grains h 2 position,
Voronoi velocity) are marginal.

**What the junction tables show.**

- **Smoothing pays on the network beds.** Raw points are 1.5 to 2.5 times worse in velocity
  and 1.4 to 1.7 times worse in position than their smoothed versions; on the axis-aligned
  tricrystal beds smoothed and raw are equal. The mesh's feature vertices beat the
  voxel squares, both raw and smoothed: they sit closer to the line before smoothing (CGAL
  places them on the detected polyline, inside the 2 x 2 squares).
- **The 120-degree constraint helps only where it holds or where its offset cancels.**
  - On the Voronoi cluster (power diagram, angles not 120 degrees) wedge120 is biased in
    position: 1.54 against 0.90 um at h 4. Its velocity is still the best, by a marginal
    0.010 um; that a constant offset cancels between states is a hypothesis, not tested.
  - On the driven cluster (120 degrees, the only curvature-flow network) wedge120 ties with
    mesh-smooth, which is nominally better (velocity 0.72 against 0.76 at h 4, 0.39 against
    0.41 at h 2); wedge120 wins velocity only on the prescribed-flow beds. Its intervals are
    wide (0.59 to 0.93 at h 4) because a few stations fail in some states.
  - On the four grains wedge120 wins both position and velocity.
- **Free wedges never win.** With free angles and a shared apex the fit is poorly
  conditioned, and wedgefree is worse than plain smoothing everywhere. On one h 2 tricrystal
  placement, wedgefree-vox lost the line (coverage 0.50).
- **The tricrystal and herring are axis-aligned beds.** The line runs along x at z = 128 and
  moves in y.
  - Each placement gives one fixed staircase, so positions depend strongly on placement
    (1.8 um at h 4 with an interval of 1.5 to 2.0 over 4 placements).
  - The line moves exactly 4 um per interval, a whole number of voxels at both h, so every
    label-based velocity is exact to 0.001 um. Those velocity scores are an artefact: they are
    left out of the velocity tables, flagged in `r3_best.csv` and `r3_junctions.csv`, and left
    out of the gate.
  - Mesh-based wedge velocities on these beds (0.06 to 0.14 um) measure the mesher's lack of
    translation invariance.
- **Coverage.** Every line of every case is found. Coverage (share of truth length within h of
  an estimate) is at least 0.97 for every arm except wedgefree at h 2 on the tricrystal
  placement above.
- **Evaluator cross-check.**
  - The I0 evaluator agrees on position, to within 1% for smoothed arms. Raw arms differ by
    up to 8%, because the evaluator keeps the wall points.
  - Against the tracker's instantaneous velocity the driven errors are larger (vox-smooth
    1.07 against 0.86 at h 4; 0.76 against 0.45 at h 2). That gap is the difference between
    an interval mean and an end-point velocity on a decelerating network, common to all arms.
  - On the constant-speed Voronoi the two velocity truths agree within 5%.

**Frechet check carried over from v1** (lines bounding the face with the largest normal
displacement in each interval). Values for vox-smooth / mesh-smooth / wedge120-mesh, in um:

| case | h 4 | h 2 |
|---|---|---|
| four grains | 1.79 / 1.47 / 1.27 | 0.92 / 0.80 / 0.74 |
| Voronoi | 1.65 / 1.55 / 2.05 | 0.95 / 0.87 / 1.04 |
| driven | 1.61 / 1.50 / 1.38 | 0.99 / 0.85 / 0.80 |

These are no worse than on all lines (`frechet_mean_um`). Near the largest motion no line
lags or tears beyond about h/2 at h 2.

**A3b bias on the unequal-energy tricrystal** (`r3_wedge_bias.csv`). This is a diagnostic: the
wedge fits are applied to points sampled densely on the exact groundtruth surface, starting
from the truth line, at the fit scales of h 4 and h 2, states 1 to 5.

| case | fit scale | wedge120 apex offset, mean (p95) | wedgefree apex offset |
|---|---|---|---|
| tricrystal (120 degrees) | h 4 | 0.008 (0.009) um | 0.005 um |
| tricrystal | h 2 | 0.009 um | 0.036 um |
| herring (126.9 / 126.9 / 106.3) | h 4 | **0.63** (0.66) um | 0.005 um |
| herring | h 2 | **0.31** (0.32) um | 0.045 um |

The bias scales with the fit window, about 0.16 h. On voxels it is hidden under the placement
scatter of the axis-aligned bed: measured wedge120-vox is 0.60 um on herring against 1.10 on
the tricrystal at h 4. On real data, with energy ratios of 1.2 or more, a 120-degree fit would
carry about 0.15 h of bias.

## Junction-aware face means

Face RMS, area-weighted, on faces where every variant is defined. Curvature in 1/um,
displacement in um. Changes are paired against `interior`, with 95% intervals. The
"restricted truth" column is not an estimator: it scores the interior mean against a different
target, the truth over the interior the estimator sees, and shows how much of the error is
coverage. Bold marks it only to show that gap.

**Curvature.**

| case | h | truth RMS | estimator | interior (default) | whole | extrap | restricted truth | boundary |
|---|---|---|---|---|---|---|---|---|
| four grains | 4 | 5.1e-4 | D3 | 3.7e-4 | = | 3.6e-4 | **1.7e-4** | |
| four grains | 4 | | D4 | 5.3e-4 | 1.6e-3 | 1.9e-3 | **2.3e-4** | |
| four grains | 4 | | mesh | 5.4e-4 | 1.1e-3 | 5.3e-4 | 5.3e-4 | 9.4e-4 |
| four grains | 2 | | D3 | 2.3e-4 | = | 2.3e-4 | **1.4e-4** | |
| four grains | 2 | | D4 | 2.8e-4 | 1.8e-3 | 3.2e-3 | **1.3e-4** | |
| four grains | 2 | | mesh | 3.6e-4 | 7.5e-4 | 3.7e-4 | 3.7e-4 | 6.4e-4 |
| Voronoi (flat) | 4 | 0 | D3 | 1.1e-3 | = | 1.2e-3 | 1.1e-3 | |
| Voronoi (flat) | 4 | | D4 | 1.5e-3 | 3.3e-3 | 2.1e-3 | 1.5e-3 | |
| Voronoi (flat) | 4 | | mesh | 1.2e-3 | 2.9e-3 | 1.2e-3 | 1.2e-3 | 3.3e-3 |
| Voronoi (flat) | 2 | 0 | D3 | 3.4e-4 | = | 3.5e-4 | 3.4e-4 | |
| Voronoi (flat) | 2 | | D4 | 4.0e-4 | 4.5e-3 | 2.2e-2 | 4.0e-4 | |
| Voronoi (flat) | 2 | | mesh | 1.1e-3 | 3.4e-3 | 1.1e-3 | 1.1e-3 | 3.7e-3 |
| driven | 4 | 6.8e-3 | D3 | 2.2e-3 [1.8, 2.6] | = | 2.2e-3 | **8.7e-4** | |
| driven | 4 | | D4 | 3.4e-3 | 2.4e-3 | 4.9e-3 | **2.0e-3** | |
| driven | 4 | | mesh | 1.3e-3 | 1.9e-3 | 1.4e-3 | **9.1e-4** | 1.9e-3 |
| driven | 2 | | D3 | 1.2e-3 [0.8, 1.5] | = | 1.2e-3 | **3.7e-4** [0.32, 0.43] | |
| driven | 2 | | D4 | 1.6e-3 | 2.4e-3 | 2.1e-2 | **3.6e-4** | |
| driven | 2 | | mesh | 9.2e-4 | 1.8e-3 | 9.6e-4 | **7.7e-4** | 1.7e-3 |
| tricrystal | 4 / 2 | 3.2e-3 | D3 | 6.1e-4 / 1.4e-4 | = | 6.4e-4 / 1.3e-4 | 6.1e-4 / 1.3e-4 | |

**Displacement.**

| case | h | truth RMS | estimator | interior | whole | extrap | restricted truth |
|---|---|---|---|---|---|---|---|
| four grains | 4 / 2 | 0.89 | D4 | 0.14 / 0.065 | 0.20 / 0.16 | 0.81 / 0.64 | **0.090 / 0.028** |
| four grains | 4 / 2 | | mesh | 0.11 / 0.046 | **0.090 / 0.040** | 0.13 / 0.056 | 0.084 / 0.030 |
| Voronoi | 4 / 2 | 1.66 | D4 | 0.055 / 0.012 | 0.21 / 0.24 | 0.082 / 0.028 | 0.055 / 0.012 |
| Voronoi | 4 / 2 | | mesh | 0.036 / 0.011 | 0.036 / 0.015 | 0.036 / 0.011 | 0.036 / 0.011 |
| driven | 4 / 2 | 2.53 | D4 | 0.31 / 0.20 | 0.45 / 0.32 | 0.36 / 1.34 | **0.071 / 0.035** |
| driven | 4 / 2 | | mesh | 0.20 / 0.12 | **0.11 / 0.068** | 0.20 / 0.13 | 0.083 / 0.061 |

**What the face-mean tables show.**

- **The floor of 2e-4 to 6e-4 per um has two parts.**
  - On curved network faces (four grains, driven) it is mostly coverage. The interior mean
    estimates the interior truth well; the faces just curve differently next to their
    junctions. Restricting the truth to what D3 sees cuts its RMS by 1.6 to 3.1 times: driven
    at h 2, 1.2e-3 to 3.7e-4 per um, difference -7.9e-4 [-1.1e-3, -4.8e-4]. D4 drops by 2.2
    to 4.3 times.
  - On the flat Voronoi faces (truth 0 everywhere) restricting changes nothing. That part is
    estimator noise from the faces' few interior points: 3.4e-4 (D3) and 4.0e-4 (D4) per um
    at h 2.
- **Linear extrapolation does not recover the whole face.** It changes D3 and the mesh by 0 to
  9% (not "under 5%" as first logged in N78) (D3 driven h 4: -3.7e-5 [-7.9e-5, -6e-7]). It makes D4 worse, up to 14 times on
  small-coverage faces, because the per-voxel D4 field gives an unstable gradient. The
  junction regions bend more than a linear trend in the interior predicts.
- **The boundary-only mesh curvature is worse than the masked mesh mean.** On networks it is
  1.4 to 3.3 times worse (Voronoi 3.3e-3 against 1.2e-3 per um at h 4). It depends only on the
  first-row conormals at the junction lines and walls, and those carry the mesh's faceting
  near features. On a smooth test cap it is exact up to the half-row offset (1.1%,
  `test_boundary_curvature_spherical_cap`).
- **Mesh curvature should be masked.** Its interior (2 h mask) beats its whole-face mean on
  every network case, by 1.4 to 3 times.
- **D4 without its mask is better on the driven cluster at h 4** (2.4e-3 against 3.4e-3),
  but worse everywhere else.
- **Displacement: the junction-aware choice is not to mask the mesh.** Its all-triangle mean
  beats the 2 h masked mean on the driven cluster (0.11 against 0.20 um at h 4; 0.068 against
  0.12 at h 2) and on the four grains. D4's masked mean sits 3 to 6 times off the whole-face
  truth on the driven cluster (0.31 against 0.071 restricted at h 4). That matches D4's open
  item: the interior is not the face where motion varies along it.

**Floor summary** (`r3_floor.csv`; range over four grains, Voronoi and driven, curvature per um;
"restricted truth" is the interior-truth target, not an estimator):

| h | estimator | interior | restricted truth | extrap |
|---|---|---|---|---|
| 4 | D3 | 3.7e-4 to 2.2e-3 | 1.7e-4 to 1.1e-3 | 3.6e-4 to 2.2e-3 |
| 4 | D4 | 5.3e-4 to 3.4e-3 | 2.3e-4 to 2.0e-3 | 1.9e-3 to 4.9e-3 |
| 4 | mesh | 5.4e-4 to 1.3e-3 | 5.3e-4 to 1.2e-3 | 5.3e-4 to 1.4e-3 |
| 2 | D3 | 2.3e-4 to 1.2e-3 | 1.4e-4 to 3.7e-4 | 2.3e-4 to 1.2e-3 |
| 2 | D4 | 2.8e-4 to 1.6e-3 | 1.3e-4 to 4.0e-4 | 3.2e-3 to 2.2e-2 |
| 2 | mesh | 3.6e-4 to 1.1e-3 | 3.7e-4 to 1.1e-3 | 3.7e-4 to 1.1e-3 |

## Built

| piece | where |
|---|---|
| raw junction points from labels and mesh feature edges, curve smoothing, wedge fits, quadruple points, velocity matching, scoring (position, velocity, Frechet, coverage), face-mean variants, restricted truth, boundary-only mesh curvature | `python/ggm/motion/junctions.py` |
| beds | `scripts/boundary_motion/r3/beds_r3.py` |
| study, tables, gate, plot, `--reanalyse` | `scripts/boundary_motion/r3/run_r3.py` |
| tests (7) | `tests/motion/test_junctions.py` |
| results | `results/r3_*.csv`, `r3_gate.json`, `r3_study.png` |

No shared module was edited. The mesher's feature edges are read from the `.xmesh` that
`recon_r1.mesh_volume` leaves in a work directory.

## Open items

- **The tricrystal beds are axis-aligned.** A rotated tricrystal (or the box-axis analysis of
  D3) would give placement-independent position numbers, and non-integer-voxel motion would
  give real velocity numbers.
- **Settings not tuned.** The bandwidth (2 h) and the wedge window (1 to 4 h, slab 1 h) were
  fixed from a one-state pilot. A sweep, scored out of sample, is open.
- **Wedge stations fail in some driven states**, which widens the wedge120 intervals there. The
  failure modes are not inspected.
- **A junction-aware curvature that works.** For example, the boundary identity using the
  wedge fit's apex conormals (120 degrees or fitted) instead of first-row triangles, or a
  partial-ball D3 next to junctions.
- **Velocity truth.** Interval-mean (secant) truth is used. The instantaneous truth differs by
  up to 0.3 um per interval on the decelerating driven cluster, the same for all arms.
- **Not tested:** label noise, missing voxels, anisotropic voxels, triple lines that vanish
  (T2).
- **Shared-file overlap.** `DECISIONS.md` is touched only by appended rows N76 to N79.
