# Boundary motion: plan (v2, simulation first)

Owner: Frankie. Approved 2026-11-30 (decision D-20261130-N8). The full plan, with the error
model, estimators, simulator tiers, metrics, gates, steps and loop, is the Claude doc
"Boundary motion: autoresearch plan" (https://claude.ai/artifact/ThTx4T7phbVFEVGKMmSgUR).
This file holds one section per step, committed before the step runs. The earlier data-first
plan is `PLAN_v1_data_first.md`; its derivations stay in `ANALYSIS.md`.

Naming: simulator reference values are "groundtruth" (one word). Tags: shmem project
`graingrowth`; facts start "GrainGrowth boundary motion <step>:"; commits start
"GrainGrowth BM <step>:".

## I0: infrastructure

**Goal.** The shared pieces every later step uses, with no physics yet.

**Deliverables** (package `python/ggm/motion/`, scripts in `scripts/boundary_motion/i0/`):

1. Groundtruth file format (one `.npz` or `.h5` per state, plus a JSON header): per state the
   label volume on a fine grid or a fine mesh, per-face id pair, character (misorientation as
   a quaternion pair, plane where defined), assigned M and gamma, true normal velocity and
   mean curvature (per patch of the fine representation and per face mean), junction lines
   and points with positions and velocities, grain volumes, events. Documented in
   `docs/boundary_motion/groundtruth_format.md`.
2. Property model schema: a JSON description of the "material" (classes over character,
   each with mean and scatter of M*gamma and gamma, plus a background), and a sampler.
3. Virtual experiment: groundtruth state -> measured label volume at spacing h (cubic and
   anisotropic), centre-point or majority sampling, optional corruptions (label noise near
   boundaries, layer shifts, rigid motion, missing voxels), seeded. Output in the same
   `.npz` layout as `data/anneal0_4um.npz`.
4. Evaluator: given groundtruth states and an estimator's per-face (and optionally
   per-patch, per-junction) output, the metrics of the plan: face velocity RMS and bias, face
   curvature RMS and bias, surface distance mean and p95, junction position error, noise
   floor, cost; bootstrap intervals over faces; one JSON line plus a CSV.
5. A trivial reference estimator to exercise the evaluator end to end: D1 swept volume per
   face with a naive voxel-face-count area.
6. Tests (pytest) for each piece.

**Judging rule (done when).** A hand-made sphere of radius 40 um shrinking by a known 4 um,
voxelized at h = 4 and h = 2 um, passes through virtual experiment, the D1 reference
estimator and the evaluator, and the evaluator reports the face velocity error of the naive
estimator at both spacings with intervals; the error at h = 2 um is smaller than at 4 um.
All tests pass. Runtime of the whole demo under 2 minutes.

**Budget.** 2 hours of runs; implementer Opus. No simulator dynamics, no meshing in I0.

**Stop rule.** If the format cannot hold junction data cleanly, ship faces and grains and
record junctions as an open item rather than stall.
