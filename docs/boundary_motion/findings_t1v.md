# T1v findings: verification of the T1 front tracker

Branch `feature/boundary-motion-t1v`. Gate: items 1 to 5 pass. After review, the time-step
study uses four step sizes (factors 1, 0.5, 0.25, 0.125) and takes the order from the last two
halvings: every case is first order or better (0.95 to 2.02). The first version measured the
sphere (0.74) and cylinder (0.54) before the asymptotic range; D-N53 is superseded by D-N55.
No geometry is dropped from the bed.

![convergence in mesh size and time step](results/t1v_convergence.png)

Left: error after 5 intervals against the mesh edge (exact solutions, or the next finer mesh
for the curvature-flow cases without one). Right: change of the result when the time step is
halved (error against the exact flow map for the four-grain quadruple point).

![junction angles and MacPherson-Srolovitz](results/t1v_junctions.png)

Left: deviation from the equilibrium dihedral angle over time (dotted line: the 2 degree
gate). Middle: the same against mesh edge, at the line (fit) and on the first row of
triangles. Right: tracker volume rate per grain and state against
-2 pi M gamma (L - E/6) measured on the mesh.

![driven Voronoi cluster](results/t1v_driven.png)

The cluster under v = M gamma kappa + c_ij with independent random c_ij (item 4): labels,
face displacement against c, the per-grain-law test of N37, and mesh quality.

Reproduce (about 4 minutes on 3 cores for the script, 92 tests on the track branch):

```bash
uv run --group dev python -W ignore scripts/boundary_motion/t1v/run_t1v.py --out runs/t1v
uv run --group dev python -W ignore scripts/boundary_motion/t1/run_t1.py --out runs/t1
uv run --group dev pytest -q tests
```

Slim results go to `docs/boundary_motion/results` (`--results <folder>` to write elsewhere):
`t1v_convergence.csv`, `t1v_orders.csv`, `t1v_junctions.csv`, `t1v_ms.csv`,
`t1v_curvature_faces.csv`, `t1v_driven_faces.csv`, `t1v_driven_states.csv`, `t1v_gate.json`.
`--only driven_draws` adds the survey of c_ij draws (not committed).

## Gate

| item | clause | result |
|---|---|---|
| 1 | closed forms within 1% | pass; worst 2.9e-4 (four-grain surface), table below |
| 1 | 120 degrees within 2 degrees under curvature flow | pass; worst line mean 0.86, worst RMS 0.32 degrees (Voronoi, 4 um) |
| 1 | volume drift under 0.1% | pass; grain volumes sum to the box to 2e-15; labels vs mesh at most 1.0e-4 |
| 1 | first order or better in mesh size | pass; orders 1.4 to 2.7, or round-off |
| 1 | first order or better in time step | pass; 0.95 to 2.02 over the last two of three halvings |
| 2 | MacPherson-Srolovitz per grain, tolerance 1% of 2 pi M gamma max(L, E/6) | pass; worst 0.05% (rate), 0.13% (per interval) |
| 3 | unequal M and gamma, Herring balance | pass; angles within 0.011 degrees, position 3.0e-4 |
| 4 | independent speeds on curved faces, 5 intervals without folding | succeeds; 0 chain breaks, can join the bed |
| 5 | triangle quality | minimum 0.24; not limiting accuracy, limits cost; not changed |

## Item 1: closed forms and convergence

Bed parameters of T1 (D-N34), 5 intervals. Cylinder and tricrystal run as slabs four edges
deep (same solution). Error is at t = 5; "rel" is against the radius, the distance
travelled (tricrystal 20 um, quadruple point 27 um) or the RMS face displacement.

| geometry | quantity | error (um) at mesh edges, coarse to fine | rel at finest | mesh order | time-step order |
|---|---|---|---|---|---|
| sphere | radius | 0.022, 0.0038, 0.00054 (24, 12, 6 um) | 9.6e-6 | 2.7 (mostly time-step error, see below) | 0.97 |
| cylinder, kappa + c | radius | 0.0033, 0.00039, 1e-8 (14, 6.8, 3.4 um) | 1.2e-10 | not quoted (mesh error 1.3e-4 um at 6.8 um, 1e-8 um or less at 3.4 um) | 0.95 |
| tricrystal | triple-line position | 0.016, 0.0039, 0.00098 (11, 5.6, 2.8 um) | 4.9e-5 | 2.0 | 1.00 |
| four grains, flow map | surface RMS | 0.0089, 0.0035, 0.0012 (16, 8, 4 um) | 2.9e-4 | 1.4 | |
| four grains, flow map | surface max (reported) | 0.070, 0.041, 0.026 | 6.0e-3 | 0.7 | |
| four grains, flow map | quadruple point | 2.8e-5, 1.8e-5, 3.3e-6 | 1.2e-7 | 1.5 | 2.02 |
| Voronoi, power diagram | vertex to exact plane, max | 2.5e-12, 1.5e-12 (17, 8 um) | 7e-14 | round-off | round-off |
| four grains, curvature | face displacement vs next mesh, RMS | 0.016, 0.0026 (16, 8 um) | 5.2e-4 | 2.6 | 0.99 |
| Voronoi, curvature | face displacement vs next mesh, RMS | 0.13, 0.034 (17, 8 um) | 3.3e-3 | 1.9 | 0.98 |
| tricrystal, unequal energies | triple-line position | 0.024, 0.0061 (11, 5.6 um) | 3.0e-4 | 2.0 | |

- **Mesh size: second order where there is curvature, exact where faces are planar.** The
  max-norm surface error of the four-grain flow map falls more slowly (0.7); it is 0.026 um
  at 4 um edges and is reported, not gated (D-N39).
- **Time step: first order once in the asymptotic range.** Changes on halving the step, from
  factor 1 to 0.125: sphere 1.45e-3, 8.67e-4, 4.42e-4 um (order 0.97); cylinder 1.07e-4,
  7.38e-5, 3.83e-5 um (0.95); tricrystal 5.53e-5, 2.79e-5, 1.40e-5 um (1.00); four-grain
  curvature 4.02e-4, 2.05e-4, 1.04e-4 um (0.99); Voronoi curvature 6.61e-4, 3.38e-4,
  1.71e-4 um (0.98); the quadruple point's error against the exact flow map is second order
  (2.02). The first halving is pre-asymptotic because the explicit tangential relaxation has a
  rate times step near 1 there. On the sphere the time-step error is not small against the mesh
  error: at 12 um edges the default-step error of 3.82e-3 um is about 3.20e-3 um time step
  (84%) and 6.2e-4 um mesh (16%), so its "mesh order 2.7" is mostly a time-step effect (the
  step scales with the edge squared); it is still 6e-5 of the radius. On the cylinder the
  mesh error is 1.3e-4 um at 6.8 um edges and 1e-8 um or less at 3.4 um (a separate study at
  3.4 um is second order in the step), so no mesh order is quoted. The relaxation strength is
  now computed after the final-step clamp of each interval (reviewer fix; sphere, cylinder and
  tricrystal unchanged).
- **Junction angles.** Worst over states 1 to 5:

| case | mesh (um) | lines / points | worst line mean (deg) | RMS over points | max over points | first row of triangles, RMS |
|---|---|---|---|---|---|---|
| tricrystal | 2.8 | 1 / 1 | 0.002 | 0.001 | 0.002 | 0.36 |
| four grains, curvature | 4.0 | 4 / 138 | 0.09 | 0.18 | 2.4 | 0.31 |
| Voronoi, curvature | 4.1 | 28 / 435 | 0.86 | 0.32 | 3.4 | 1.7 |
| Voronoi, curvature | 8.2 | 28 / 177 | 2.0 | 0.71 | 4.2 | 3.5 |
| Voronoi, driven | 4.1 | 28 / 435 | 0.89 | 0.38 | 3.9 | 2.4 |

  The angle is taken at the line from a quadratic fit of each face (D-N39); the first row of
  triangles alone reads 0.3 to 1.7 degrees off because it sits half a row away. The gate is
  judged on the line mean and the RMS; the pointwise maximum (2.4 and 3.4 degrees) exceeds
  2 degrees at a few points, which in the runs inspected sat next to chain ends (quadruple
  points, walls). The Voronoi cluster starts 24 degrees RMS from equilibrium and is within
  the table's values by state 1. At 8 um edges the Voronoi worst line mean is 1.96 degrees,
  at the limit of the gate.
- **Volume.** Grain volumes sum to the box volume to 2e-15 in every run (by construction of
  the swept-volume bookkeeping), so the independent check is fine labels (0.8 um) against
  mesh volumes: 3e-6 and 1.0e-4 (four grains, first and last state), 1.8e-5 and 4.3e-5
  (Voronoi), 8.4e-5 (driven, worst of 6 states); no label chain breaks, no vertex outside
  the box.

## Item 2: MacPherson-Srolovitz

Four grains (M gamma 400 um^2 per interval) and the 9-grain cluster (200 um^2), states 1 to
5. L is the edge sum of length times exterior angle on the mesh, E the triple-line length; a
wall edge counts with its deviation from a right-angle contact, so a grain cut by the box is
treated as part of its mirror image (D-N39). Errors are relative to 2 pi M gamma max(L, E/6);
rates reach 7.9e4 um^3 per interval.

| case | mesh (um) | rate, max rel error | volume change per interval, max rel error |
|---|---|---|---|
| four grains | 16 / 8 / 4 | 1.3e-3 / 2.8e-4 / 7.0e-5 | 1.2e-3 / 1.1e-3 / 1.3e-3 |
| Voronoi | 17 / 8 / 4 | 4.9e-3 / 1.7e-3 / 4.9e-4 | 5.5e-3 / 1.6e-3 / 7.1e-4 |

The rate error falls at about second order in the mesh. The per-interval figure compares the
bookkept volume change with the trapezoid of the rate at the two states, so it carries the
trapezoid's own error (four grains: flat at 1e-3). Faces alone (grey dots in the plot) miss
the rate while wall contacts are still relaxing to 90 degrees (about 10% of the scale on an
8 um four-grain run); the wall and junction terms account for it.

## Item 3: unequal M and gamma

Tricrystal with gamma(1-2) = 1.2 gamma(arms) and half the mobility on 1-2. Exact solution:
the grim reaper with opening angle asin(0.6), dihedral angles 126.87, 126.87, 106.26.

| run | angles at t = 5 (grains 1, 2, 3) | triple-line position |
|---|---|---|
| started on the exact profile, 5.6 um | 126.872, 126.872, 106.256 | error 0.0061 um of 20 (3.0e-4) |
| started on the equal-energy profile (120 each) | 126.872, 126.872, 106.255 from state 1 on | line speed 7.65, 5.03, 4.60, 4.38, 4.24 um per interval, relaxing to 4 |

The junction finds the Herring angles within the first interval; the arms take longer to
reach the steady profile.

## Item 4: independent speeds on curved faces (N37 follow-up)

`geometries.voronoi_curvature(m_gamma=100 um^2, c_max=4 um)`: the bed's 9 seeds, every face
with its own c_ij uniform in (-4, 4) um per interval, plus curvature. 4 um edges, 30797
triangles, 2038 steps, 74 s for run, groundtruth and checks when sharing 3 cores.

| check | result |
|---|---|
| states, validate and reload | 6 of 6 |
| label chain breaks (folding), all states | 0 |
| labels vs mesh volume, max rel | 8.4e-5 |
| D1 and evaluator at h = 4 um | 125 of 125 face intervals matched; D1 RMS 0.81 um naive, 0.29 um Crofton |
| face displacement per interval | RMS 2.64 um, max 5.68 um |
| 8 um against 4 um mesh, cumulative face displacement | RMS 0.06 um (0.47%) |
| face displacement against c_ij | correlation 0.95; differs by 0.87 um RMS, 2.0 um max per interval |
| per-grain law fitted to 24 faces, error on the 25th | 2.58 um per interval RMS, 98% of the RMS speed (compatible cluster: 2e-14 um) |
| min triangle quality, min face area ratio at t = 5 | 0.27, 0.50 |

- **It can join the bed.** Faces bend, junctions stay at 120 degrees (table in item 1), and
  no per-grain law predicts the face speeds. It has no exact solution; its check is the 8 um
  against 4 um agreement.
- **Why the earlier attempts failed.** With constant speeds and no curvature the junction
  kinks fold (T1). With curvature, the one failure inspected here was a narrow face squeezed
  out between two triple lines, a real topology change, not a numerical one. So the draw of
  c_ij has to keep every face alive. In a survey at 8 um edges, run before the relaxation
  change, all 16 draws of the packaged generator finished 5 intervals with 0 chain breaks
  (end quality 0.10 to 0.43, smallest face-area ratio 0.19 to 0.69); draw 5 is the default.
  3 of 12 draws of an earlier generator did not finish.
- **Not done:** `run_t1.py` still lists `voronoi_indep`; T1v writes the new case to
  `runs/t1v/voronoi_driven` in the groundtruth format (D-N41).

## Item 5: triangle quality

Minimum over each run (1 = equilateral): sphere 0.97, tricrystal 0.85, cylinder 0.77,
Voronoi power diagram 0.36 (16 and 8 um), four grains curvature 0.39, Voronoi curvature
0.28, driven 0.27, four-grain flow map 0.24. The junction cases start at 0.58 and fall as
faces shrink or grow at triple lines. It does not limit accuracy at the gate's level: the
case with the worst quality meets its exact solution to 2.9e-4. It limits cost: steps per
interval grow from 254 to 576 over the driven run, and the 4 um curvature tasks take 140 and
170 s (sharing 3 cores) for three meshes and two step halvings. No remeshing was added
(D-N42).

## What changed in the tracker

| change | where | why |
|---|---|---|
| tangential relaxation lifts vertices back onto curved faces (quadric fit to neighbours) | `network.py` `smooth`, `_lift` | the sphere error stopped falling at 7.6e-4 um between 12 and 6 um edges; mesh order now 2.7 |
| relaxation strength per unit of time, tied to the default step (`relax_ref`) | `evolve.py` `run` | the end mesh no longer depends on the step count; default runs relax as before |
| `measure.py`: junction angles, mean width, triple-line length, MacPherson-Srolovitz rate | new | items 1 and 2 |
| `tricrystal(gamma_v, m_v_ratio, profile_gamma_v, depth)`, `cylinder(depth)`, `voronoi_curvature` | `geometries.py` | items 3 and 4, thin slabs for convergence; defaults unchanged |

The bed changed, so `run_t1.py` was rerun and `results/t1_*` recommitted. The T1 gate still
passes. Differences: sphere radius error 1.34e-5 to 9.58e-6, tricrystal 2.90e-5 to 2.87e-5,
`voronoi_indep` chain breaks 3696 to 3612 and steps 644 to 775; the D1 columns of the five
gated geometries are unchanged at three decimals. `findings_t1.md` still quotes the old
figures. No shared module was edited. A first version of the per-time relaxation, tied to
the snapshot interval, made the 4 um curvature runs exceed 10 minutes; that run was stopped
and the rule replaced (D-N40).

## Open

- The explicit relaxation makes the first step halving pre-asymptotic; an implicit or
  sub-stepped relaxation would remove that, but the errors are 6e-5 of the radius or less.
- The lift removes only part of the off-surface error of a large tangential shift (about
  40% in the unit test); the rest is probably the tilt of the vertex normal, untested.
- Remeshing (flips or collapses at snapshot boundaries) for longer runs and for faces that
  vanish; nothing here handles a topology change.
- The four-grain curvature case moves little (about 1 um per interval).
- The titles of some plot panels are clipped.
