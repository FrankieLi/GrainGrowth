# T2 findings: intermediate simulator (threshold dynamics)

Branch `feature/boundary-motion-t2`. **Status: incomplete, stopped over budget.** The simulator,
its measurements, the run driver and 18 tests are in place. The refinement study ran. The two
main runs at 100 to 500 grains (isotropic and anisotropic, 256^3) were not started, so there
are no plots, no `t2_gate.json`, and the growth-law and size-distribution clauses are
unmeasured. The refinement clause fails as defined (below). Decisions D-20261130-N64 to N68.
Not merged; the next step is Frankie's call (D-20261130-N98).

No figures yet: `run_t2.py plots` needs the main-run CSVs.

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
- `t2/setup.py`, `scripts/boundary_motion/t2/run_t2.py`, `t2_property_model.json`,
  `tests/motion/test_t2.py`.

## G-sim clauses

| clause | measured | where | status |
|---|---|---|---|
| 100 to 500 grains | not run; pilots have 61 to 110 grains | - | not done |
| MacPherson-Srolovitz per grain | RMS 0.4% to 1.2% of 2 pi m max(L, E/6), mean within 0.4% | `t2_refine_levels.csv` (iso) | met in pilots (tolerance 5%) |
| equal-energy junction angles | mean 119.94 to 120.00, RMS over line pieces 1.2 to 2.1 degrees | `t2_refine_levels.csv` (iso) | met in pilots (1 and 3 degrees) |
| Herring angles, unequal energies | tricrystal within 1.8 degrees | printed, not committed | met (2 degrees) |
| refinement of face groundtruth | displacement 18%, curvature 27%, area 7.5% between 1 um and 0.5 um | `t2_refine.csv` | **fails** (5% and 10%) |
| volume conservation | sum of grain volumes equals the box to round-off; ledger equals the fields to 1e-6 voxel | tests | met |
| parabolic growth, stable sizes | not measured | - | not done |
| each run at most 30 minutes | refinement study about 19 minutes; main runs projected 24 and 27 minutes | - | projected |
| unequal mobilities | class slopes 1.09 to 1.21 times assigned; low angle and general agree to 2% relative | pilot, printed | partly shown |

### Refinement (`t2_refine.csv`, `t2_refine_levels.csv`, `t2_refine_faces.csv`)

One structure (112 seeds in a 128 um box, the density planned for the main runs) on grids of
64 to 256 voxels per side. Kernel widths are fixed in voxels, so grid and time step refine
together. Each grid runs 100 min of relaxation and one 300 min interval. Each grid is compared
with the finest of its run over faces of at least 64 um^2 (area-weighted RMS difference,
relative to the RMS of the finest values).

Isotropic, reference 256 voxels (0.5 um):

| voxel (um) | faces matched of 415 | displacement | displacement (um) | velocity | curvature | area |
|---|---|---|---|---|---|---|
| 2 | 370 | 0.511 | 1.85 | 0.987 | 0.457 | 0.194 |
| 1.33 | 396 | 0.272 | 1.00 | 0.831 | 0.305 | 0.112 |
| 1 | 404 | 0.184 | 0.68 | 0.464 | 0.271 | 0.075 |
| 0.67 | 410 | 0.108 | 0.41 | 1.211 | 0.136 | 0.034 |

Anisotropic, reference 192 voxels (0.67 um):

| voxel (um) | faces matched of 409 | displacement | displacement (um) | velocity | curvature | area |
|---|---|---|---|---|---|---|
| 2 | 353 | 0.679 | 2.39 | 1.243 | 0.774 | 0.246 |
| 1.33 | 392 | 0.435 | 1.56 | 0.699 | 0.511 | 0.151 |
| 1 | 398 | 0.298 | 1.07 | 0.638 | 0.378 | 0.102 |

Reading:
- The differences fall roughly in proportion to the voxel size, so convergence is about first
  order. At the planned 1 um voxel the displacement groundtruth is 0.68 um (18%) from the
  0.5 um run, and the error against the limit is larger than that.
- This study compares whole trajectories from the same seeds. Coarser grids coarsen faster
  (61, 63, 64, 67, 69 grains from 2 um to 0.5 um), so faces differ because the structures
  differ. It does not separate that from the error of measuring a given structure.
- Within one run the displacement is the swept volume of that run's own fields (the ledger is
  exact), so it is consistent with the labels the virtual experiment samples. The separate
  measurement checks are: sphere area +0.3% to +0.4%, sphere curvature +0.1% to +0.2%, Kelvin
  cell total area -1.0% to -1.5%.
- The velocity column is not usable as it stands: a 4-step window on faces that appear or
  vanish gives outliers (1.21 at 0.67 um).

Per level (isotropic): slope of v against m kappa 1.097, 1.079, 1.068, 1.069, 1.061 from 2 um
to 0.5 um; MacPherson-Srolovitz RMS 1.16%, 0.89%, 0.88%, 0.54%, 0.42%; angle RMS 1.58 (one
piece), 2.09, 1.65, 1.41, 1.18 degrees. Anisotropic slope: 1.096, 1.084, 1.078, 1.074.

### Velocity against curvature

Face velocity (swept volume over area) against m times the interior curvature has a slope of
1.06 to 1.10 with correlation 0.97 to 0.998, and the slope barely moves with resolution. The
MacPherson-Srolovitz check holds to 0.4%, so grain volume rates are right. The curvature is
measured only where no third grain is felt (a median of about 40% of a face's area in the
pilots); the remaining rim near triple lines is where the excess must sit. It is not shown
whether that is a property of the true flow or of the kernel's rounding at junctions. Either
way, a fit of v on kappa on T2 data would read mobilities 6% to 10% high. (R3 found the same
interior-versus-whole-face effect in the estimators.)

### Other checks (printed in the session, not committed as CSV)

- Shrinking sphere against R^2 = R0^2 - 4 m t: rate error -0.25% to +0.85% for one kernel and
  the ends of the two-kernel range, -0.6% to -1.0% for a mid-range mobility.
- Mean width on Kelvin cells within 0.2% to 0.4% after extrapolating the smoothing width to
  zero (3% and 6% low without it); triple-line length within 0.2% to 0.4%.
- Anisotropic pilot (90 grains): measured against Herring angles by bin, errors -1.1 to +1.6
  degrees, RMS 2.8 degrees over 2034 angles; class fit over assigned mobility: twin 1.21
  (7 faces), low angle 1.09 (124), general 1.11 (321); one mobility for all faces leaves 1.56
  times the residual; 0 kernel-triangle violations.

## Limits found

- **Mobility contrast.** With these kernels a slow boundary has a heavy kernel, and a third
  grain is nucleated along it once the kernel masses break the triangle inequality. At equal
  energies that is a mobility ratio of 4 (seen: grain 3 spread along the slow 1-2 boundary).
  The T2 model is 1 : 0.6 : 0.45 with kernels spanning 3.5 (D-N65). The I0 example model
  (factor 10 or more) cannot be run this way.
- **Grid.** 512^3 does not fit 30 minutes or 16 GB. The plan is 256^3 at 1 um (h / 4) in a
  256 um box, which is 64^3 at h = 4 um, not 128^3.
- **Coarsening per interval.** A 4 um RMS displacement raises the mean radius by about 2.3 um,
  so 500 grains at state 0 leave about 120 after 5 intervals.

## Stop rule

The refinement clause is not met. Measured errors are in the tables above. The plan's fallback
is the level-set simulator. Before switching, one more study of about 10 minutes is proposed:
relax once on the finest grid, down-sample that state to each grid, run one short interval.
That separates trajectory divergence from groundtruth measurement error. If the per-face error
from a common state is a few percent, the remaining issue is first-order junction accuracy,
which a finer grid or smaller kernel addresses, and a level set would not obviously fix.

## Reproduce

```bash
uv run --group dev pytest -q tests                                        # 110 pass
uv run --group dev python scripts/boundary_motion/t2/run_t2.py refine --fine   # about 19 min
uv run --group dev python scripts/boundary_motion/t2/run_t2.py spheres
uv run --group dev python scripts/boundary_motion/t2/run_t2.py herring
```

Not yet run (each about 25 minutes on 3 cores): `run_t2.py iso`, `run_t2.py aniso`, then
`plots` and `gate`. The `plots` and `gate` commands and the virtual-experiment + D1 + evaluator
chain on full states have only been exercised by the 64^3 test, not at scale.

## Open items

- Main isotropic and anisotropic runs; growth law, size distribution, plots, gate.
- Refinement from a common state; a longer or event-free window for the velocity groundtruth.
- The 1.06 to 1.10 slope of v against m kappa: decide whether curvature should cover the rim.
- No mesh and no junction arrays in the states, so the evaluator's surface-distance and
  junction metrics are unavailable on T2.
- The box is periodic: a grain can appear in two pieces in a sampled volume, and a pair can
  share two faces.
- Curvature is NaN on faces with no interior (about 10% to 17% of faces in the pilots).
- Mid-range mobilities run about 1% slow on spheres; cause not found.
- The `spheres` and `herring` CSVs were written to a scratch folder only and need a rerun
  into `docs/boundary_motion/results/` (seconds each).
