# T2 findings: intermediate simulator (threshold dynamics)

Branch `feature/boundary-motion-t2`. **Status: finished at Frankie's request (D-N104); G-sim not
passed as pre-registered.** Both main runs (isotropic and anisotropic, 256^3 at 1 um) and the
common-state refinement study ran. Passed: MacPherson-Srolovitz, junction angles, Herring
angles, parabolic growth, stable sizes, unequal mobilities, spheres. Failed:
- refinement: also from a common state, 14% to 15% (displacement) and 19% (curvature) at 1 um
- grain count: the last two isotropic states have 89 and 68 grains
- run time: 37 and 45 min, timed with three jobs at once
- volume: the tolerance as written (1e-9); the error is float32 round-off of 1e-7
- velocity (named in the PLAN clause; N67 graded displacement instead): at 1 um the face
  velocity differs from 0.5 um by 29% (iso) and 34% (aniso) on persistent faces. M1 would
  inherit this error from T2 face velocities.
Decisions D-20261130-N64 to N68, D-20261130-N105 to N109. Not merged.

Figures: `results/t2_gsim.png` (isotropic G-sim), `results/t2_refine.png` (both refinement
studies), `results/t2_aniso.png` (classes, mobility read-back, events). Gate:
`results/t2_gate.json`.

## What was built

- `python/ggm/motion/t2/sim.py`: Esedoglu-Otto threshold dynamics with two Gaussian kernels
  per pair (energy from a s_alpha + b s_beta, mobility from a / s_alpha + b / s_beta), a
  sub-voxel threshold (best phase, second phase, fraction), one FFT per grain on its padded
  periodic box, a per-step phase-to-phase volume ledger.
- `t2/measure.py`: face area (voxel faces weighted by 1 / |n|_1), face curvature and normal
  from the level sets of the smoothed pair field, mean width and triple-line length per grain,
  dihedral angles at triple lines.
- `t2/run.py`: snapshots as I0 groundtruth states when the RMS face displacement reaches 4 um;
  displacement from the swept-volume ledger; centred velocities; events `face_vanish` (time,
  cause, area, M gamma, gamma, class), `grain_vanish`, `face_appear`.
- `t2/setup.py`, `scripts/boundary_motion/t2/run_t2.py` (sub-commands spheres, herring, iso,
  aniso, refine, refine-common, rim, plots, gate), `t2_property_model.json`,
  `tests/motion/test_t2.py`.

## G-sim clauses (`results/t2_gate.json`)

| clause | measured | tolerance | status |
|---|---|---|---|
| 100 to 500 grains | iso 499, 271, 175, 117, 89, 68; aniso 498, 302, 185, 138, 104 | all | **fails** (iso 4, 5) |
| MacPherson-Srolovitz | RMS 0.56% to 0.80%, mean within 0.34%, 1156 grain states | 5% | met |
| equal-energy angles | mean within 0.007 deg; RMS 1.33 to 1.85 deg | 1 and 3 deg | met |
| Herring, tricrystal | within 1.76 deg (`t2_herring.csv`) | 2 deg | met |
| Herring, network | bins -1.12 to +0.58 deg, RMS 2.6 deg, 28248 angles | reported | - |
| refinement, trajectories | displacement 18%, curvature 27% at 1 um (`t2_refine.csv`) | 5%, 10% | **fails** |
| refinement, common state | 14% (iso), 15% (aniso); curvature 19% (`t2_refine_common.csv`) | 5%, 10% | **fails** |
| volume | ledger 9e-11 voxel (sphere tests); sum of grains vs box 1.1e-7 | 1e-9 written | **fails as written** |
| parabolic growth | R^2 of mean R^2 on t 0.9934, slope 0.530 um^2/min | 0.99 | met |
| stable sizes | CV 0.348 to 0.399 (13.5%); KS vs state 1, p 0.29 to 0.95 | 15%; 0.05 | met |
| run time | iso 36.7 min, aniso 45.2 min (three jobs at once) | 30 min | **fails as measured** |
| unequal mobilities | class slopes 1.080 to 1.097 x assigned (3 of 8 bins above 1.10), 0.991 to 1.006 x all-face | 10% | met marginally |
| sphere rate | worst 0.98% (`t2_sphere.csv`) | 3% | met |
| v dt / h | 0.995 to 1.004 on every interval | about 1 | met |

`pass.all` in the gate keeps the clauses as pre-registered in D-N67 (refinement from own
trajectories). The common-state refinement, the KS test, the class slopes relative to the
all-face slope and the run time were added on 2026-11-30 with tolerances set before the main
runs finished (D-N106). That holds for the KS test and run time; the class slopes relative to
the all-face slope were prompted by the known ~9% slope excess, after both main runs had written
state 0. None of the additions changes `pass.all`.

Notes on the failures:
- Grain count: a 4 um RMS interval coarsens 500 grains to 271 in the first interval; the
  isotropic run keeps 100 or more for states 0 to 3 only. The anisotropic run (800 seeds,
  5 states) stays within. Fewer states or more seeds would fix it; time grows with seeds.
- Volume: the sum of grain volumes misses the box by at most 1.9 voxels of 16.7 million. That
  is the round-off of float32 fractions. The 9e-11 ledger figure is from the sphere tests; in
  the main anisotropic run up to 2e-5 of the swept volume moved between labels with no shared
  face (`swept_unassigned_rel`). The 1e-9 tolerance came from 64^3 tests (D-N108).
- Run time: iso, aniso and the refinement study ran at once on 10 cores (9 threads), memory
  3.2 and 4.4 GB peak. CPU over real time was only 1.76 (iso) and 1.73 (aniso), about 5 of 10
  cores in use for the three jobs together, with large system time: contention for cores does
  not explain the times. The 24 and 27 minute projection is unverified; a solo run may not pass.

## Refinement from a common state (`t2_refine_common.csv`, `_levels.csv`, `_faces.csv`)

Relax once on the 256 grid (128 um box, 0.5 um voxels, 112 seeds, seed 31) for 100 min,
down-sample the labels to each grid by partial-volume majority (the 256 grid restarts from
its labels too), settle 50 min, then two intervals of 100 min. Comparison against the 256
grid over faces of at least 64 um^2: area-weighted RMS difference relative to the RMS of the
256 values. Velocity: a window of about 25 min on every grid (22 min at 1.33 um), only faces
present at every step of the window on both grids. 95% intervals: bootstrap over faces (the
unit is the face; faces of one structure are not independent, so the interval is indicative).

| run | voxel (um) | disp, interval 1 | disp (um) | velocity | curvature | area | disp, interval 2 |
|---|---|---|---|---|---|---|---|
| iso | 2 | 0.436 | 0.73 | 1.07 | 0.365 | 0.101 | 0.683 |
| iso | 1.33 | 0.248 | 0.44 | 0.46 | 0.252 | 0.053 | 0.397 |
| iso | 1 | 0.143 (0.125-0.162) | 0.26 | 0.29 | 0.194 (0.150-0.242) | 0.033 | 0.259 |
| iso | 0.67 | 0.056 | 0.10 | 0.16 | 0.116 | 0.013 | 0.081 |
| aniso | 2 | 0.572 | 0.99 | 1.14 | 0.320 | 0.113 | 0.751 |
| aniso | 1.33 | 0.279 | 0.51 | 0.66 | 0.287 | 0.063 | 0.348 |
| aniso | 1 | 0.153 (0.138-0.167) | 0.28 | 0.34 | 0.191 (0.167-0.218) | 0.036 | 0.208 |
| aniso | 0.67 | 0.046 | 0.09 | 0.12 | 0.087 | 0.013 | 0.067 |

Velocity, curvature and area at the end of interval 1. The 256 RMS displacement per interval is
1.78 um (iso) and 1.85 um (aniso). At state 0 (50 min after the common start) the 1 um grid
already differs by 9.7% (iso) and 10.3% (aniso) in curvature and 16% and 11% in velocity.

Reading:
- The refinement clause (5% displacement, 10% curvature at 1 um) is not met from a common
  state either.
- Grain counts differ by one or two at the end of interval 1 (90 against 91), so the error is
  mostly the grid's own error, not divergence of structure. Divergence adds to it in interval
  2 (26% and 21% at 1 um).
- Part of the error is systematic: coarse grids run fast. At 1 um faces move 7.8% (iso) and
  8.2% (aniso) further than on the 0.5 um grid in interval 1; at 2 um, 24% to 28%. So the error
  grows with the interval length and is best stated as a fraction of the interval displacement.
- The error against the limit depends on the error model. Fitting d = c (dx^p - 0.5^p) gives
  p = 0.79 (iso) and 1.32 (aniso), 0.63 and 0.48 um at 1 um. Fully systematic errors give 24%
  to 31% of the interval displacement at 1 um; independent errors per grid give 14% to 15%. The
  measured bias is about 30% of the variance, so the truth is between. Iso displacement is
  consistent with first order.
- Curvature does not fit a systematic first-order model: its difference scales with dx, not
  dx - 0.5, so the 0.5 um grid itself carries roughly 8% curvature error.
- 0.67 um differs from 0.5 um by 4.6% to 5.6% (displacement), but against the limit the same
  model gives about 0.33 um, roughly 18%; it would not meet the clause. In the 256 um box it is
  384^3, beyond 30 minutes and 16 GB anyway.

## Refinement along own trajectories (`t2_refine.csv`, pre-registered definition)

Same structure on each grid from the Voronoi seeds, 100 min relax, one 300 min interval;
faces against the finest of each run (iso 256, aniso 192).

| run | voxel (um) | faces matched | displacement | displacement (um) | velocity | curvature | area |
|---|---|---|---|---|---|---|---|
| iso | 2 | 370 of 415 | 0.511 | 1.85 | 0.987 | 0.457 | 0.194 |
| iso | 1.33 | 396 | 0.272 | 1.00 | 0.831 | 0.305 | 0.112 |
| iso | 1 | 404 | 0.184 | 0.68 | 0.464 | 0.271 | 0.075 |
| iso | 0.67 | 410 | 0.108 | 0.41 | 1.211 | 0.136 | 0.034 |
| aniso | 2 | 353 of 409 | 0.679 | 2.39 | 1.243 | 0.774 | 0.246 |
| aniso | 1.33 | 392 | 0.435 | 1.56 | 0.699 | 0.511 | 0.151 |
| aniso | 1 | 398 | 0.298 | 1.07 | 0.638 | 0.378 | 0.102 |

The velocity column of this table uses a 4-step window, which is a different physical time
on each grid, and includes faces that appear or vanish in it; it is not usable. The
common-state table above uses a common window of about 25 min and persistent faces only.

## Main runs

Isotropic (`t2_iso_*.csv`, `t2_iso_run.json`): 900 seeds coarsened to 499 grains in 137
steps, then 5 intervals of 4 um RMS displacement (744 steps, dt 3.125 min, one kernel of 2.5
voxels). MacPherson-Srolovitz residual mean -0.30%, RMS 0.71% over all resolved grain states.
Size distribution in R / <R> unchanged within counting noise.

Anisotropic (`t2_aniso_*.csv`, `t2_aniso_run.json`, states under `runs/t2/aniso`): 800 seeds to
498 grains, 4 intervals (667 steps, kernels 1.5 and 2.81 voxels). Pair classes: 89% general,
8.0% low angle, 2.5% twin. Faces vanished per interval 1826, 1061, 461, 338 (200, 116, 48, 34
grains vanished). Kernel-triangle violations 0 in every state. Slot overflow (more than 8
phases reaching a voxel, the smallest dropped): 42,938 (iso) and 125,494 (aniso)
voxel-phase entries over the run, 3.4e-9 (iso) and 1.1e-8 (aniso) per voxel per step.

Virtual experiment at h = 4 um + D1 + evaluator on the anisotropic states (`t2_aniso_d1.csv`,
chain check, not a scored comparison): l1local relative RMS 0.22 to 0.42, bias within 1.2%;
crofton 0.23 to 0.42; 99% of truth faces matched. Both arms on the same states; no selection.
At 4 um intervals the truth's own error (above) is comparable to D1's relative RMS, so this is
not a measure of D1 accuracy.

## Velocity against curvature (`t2_rim.csv`)

Face velocity against m times the interior curvature has a slope of 1.05 to 1.09 (iso main
run) and 1.04 to 1.13 (aniso), correlation 0.94 to 0.999. Test with 112 seeds at 1 um, same
faces in each comparison:
- curvature over the whole face (the level set of B_i - B_j continued past the triple lines)
  gives slopes of 1.15 to 1.38: worse, not better.
- in iso runs the slope is higher on faces with little interior (share under 0.3: 1.10 to
  1.24; share 0.5 or more: 1.05 to 1.08). Aniso does not show this (state 0: 1.049 against
  1.091), and faces mostly interior still read 1.05 to 1.09, so the excess is not only near
  triple lines.
- the slope falls under refinement (common-state levels, iso state 0: 1.157, 1.094, 1.087,
  1.060, 1.041 from 2 um to 0.5 um; state 1: 1.171 to 1.064) and as grains grow in the main run
  (1.09 to 1.05). Spheres shrink at the right rate within 1%.

So the excess is most likely the same resolution bias as the refinement result (coarse grids
run fast), not the true flow. A fit of v on kappa on T2 data at 1 um reads mobilities 4% to 10%
high; ratios between classes are not affected (0.991 to 1.006).

## Limits found

- **Mobility contrast** (accepted, D-N104). With these kernels a slow boundary has a heavy
  kernel, and a third grain is nucleated along it once the kernel masses break the triangle
  inequality. At equal energies that is a mobility ratio of 4. The T2 model is 1 : 0.6 : 0.45
  with kernels spanning 3.5 (D-N65); 0.84% of pairs clipped. The I0 example model (factor 10
  or more) cannot be run this way.
- **Grid.** At 1 um the groundtruth carries 14% to 31% of the interval displacement (model
  dependent, partly a systematic fast bias of 8%), about 29% to 34% in velocity and about 19% to
  27% in curvature against 0.5 um. 512^3 or 384^3 does not fit 30 minutes or 16 GB.
- **Coarsening per interval.** A 4 um RMS interval takes 500 grains to about 270; 5 intervals
  end below 100.

## Reproduce

```bash
uv run --group dev pytest -q tests                                                  # 170 pass
uv run --group dev python scripts/boundary_motion/t2/run_t2.py spheres              # 35 s
uv run --group dev python scripts/boundary_motion/t2/run_t2.py herring              # 13 s
uv run --group dev python scripts/boundary_motion/t2/run_t2.py refine --fine        # 19 min
uv run --group dev python scripts/boundary_motion/t2/run_t2.py refine-common        # 45 min*
uv run --group dev python scripts/boundary_motion/t2/run_t2.py rim                  # minutes
uv run --group dev python scripts/boundary_motion/t2/run_t2.py iso                  # 37 min*
uv run --group dev python scripts/boundary_motion/t2/run_t2.py aniso                # 45 min*
uv run --group dev python scripts/boundary_motion/t2/run_t2.py plots
uv run --group dev python scripts/boundary_motion/t2/run_t2.py gate --wall iso:36.7 aniso:45.2
```

* timed with the three marked jobs running at once on 10 cores.

## Open items

- Refinement: groundtruth error 14% to 31% of the interval displacement at 1 um; options are a 0.67
  um grid in a smaller
  box, carrying the error as a stated bar, or the level-set fallback (Frankie's call, D-N109).
- The 1.04 to 1.13 slope of v against m kappa, most likely resolution bias; confirm at 0.5 um.
- Solo timing of the main runs; fewer states or more seeds for the 100-grain floor.
- No mesh and no junction arrays in the states, so the evaluator's surface-distance and
  junction metrics are unavailable on T2.
- The box is periodic: a grain can appear in two pieces in a sampled volume, and a pair can
  share two faces.
- Curvature is NaN on faces with no interior (11% to 18% of faces in the anisotropic run).
- Mid-range mobilities run about 0.6% to 1% slow on spheres; cause not found.
