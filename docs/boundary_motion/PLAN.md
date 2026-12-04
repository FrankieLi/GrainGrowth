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

## T0: analytic bed

**Goal.** Closed-form shapes and flows written as groundtruth states, with every recorded
quantity checked independently, so later estimator steps can score against exact answers.

**Deliverables** (`python/ggm/motion/analytic.py` extended, new `python/ggm/motion/t0.py`
and `meshgeom.py`, scripts in `scripts/boundary_motion/t0/`, tests in `tests/motion/`):

1. Shapes (static): sphere, cylinder, inclined plane, torus, saddle (hyperbolic paraboloid),
   each with an inside test, the exact normal and kappa (= k1 + k2, sign convention D-N23) on
   the surface, exact distance where a closed form exists, a fine mesh (10 to 20 times finer
   than h = 4 um) carrying per-triangle kappa, and closed-form area and volume where they exist.
2. Flows (exact time evolution): shrinking sphere R^2 = R0^2 - 4 M gamma t, shrinking
   cylinder R^2 = R0^2 - 2 M gamma t, translating inclined plane (constant c; c = 0 is the
   zero-motion bed). States at experiment-like intervals with v dt / h near 1, each carrying
   face and patch displacement since the previous state.
3. Bed writer: one directory per shape or flow under `runs/t0/`, 32^3 to 64^3 voxels at 4 um.
4. Evaluator support for the new analytic types (exact surface distance), without changing
   evaluator behaviour for existing types.

**Judging rule (done when).** (G1) fine-mesh area and, for closed shapes, volume within 0.1%
of the closed form; (G2) discrete cotangent mean curvature on the fine mesh agrees with the
recorded kappa, area-weighted relative RMS at most 1% (saddle: RMS over max |kappa|), same
sign wherever |kappa| exceeds 5% of its scale; (G3) kinematic consistency: surface points
moved by v n delta lie on the state at t + delta with a residual that falls at least first
order in delta and is below 1% of |v| delta at delta = interval/100; (G4) radius recovered
from voxel volume at h = 4 um within 1% for sphere, cylinder and torus over 8 random
placements; (G5) voxel volume error falls at least first order over h = 4, 2, 1 um; (G6)
the whole bed, its checks and a D1 plus evaluator pass over the flows run in under a minute.
The G-sim junction-angle clause does not apply (no junctions; T1v covers it).

**Budget.** 2 hours of runs; implementer Opus. **Stop rule.** If the saddle or torus mesh
cannot meet G2 at a mesh size that runs in seconds, ship the other shapes and log it.

## T1: prescribed-velocity front tracker

**Goal.** An explicit triangulated boundary network of 2 to 10 grains whose faces move along
their normals at assigned velocities, with triple lines and quadruple points moving with their
faces and no topology changes (D-N9), writing groundtruth in the I0 format.

**Deliverables** (new `python/ggm/motion/fronttrack/` package, scripts in
`scripts/boundary_motion/t1/`, tests in `tests/motion/test_fronttrack*.py`):

1. Network data structure: vertices, triangles tagged by face (grain pair), triple-line and
   quadruple-point vertices, built from the five geometries of the plan: sphere in a matrix;
   cylinder with a constant extra driving force; translating tricrystal (grim-reaper
   travelling wave extruded to 3D, 120-degree triple lines); four grains around one quadruple
   point; Voronoi cluster of 8 to 10 grains with random per-face velocities.
2. Velocity laws per face: constant, spatially varying, and M gamma kappa + c (K4).
3. Time stepping far below the snapshot interval, with remeshing that keeps triangle quality
   but never changes topology; junction vertices move consistently with all their faces.
4. Groundtruth output per snapshot: faces (area, mean v, kappa, displacement since previous
   state), mesh with per-triangle values, junction polylines and quadruple points with
   velocities, grain volumes and rates, and fine labels next to the mesh so the virtual
   experiment can voxelize it (D-N24).

**Judging rule (done when).** Each of the five geometries runs (setup, evolution over at least
5 snapshots, groundtruth writing) in under a minute on the Mac; every state passes
`GroundTruthState.validate` and reloads; fine-label grain volumes agree with mesh volumes
within 1%; the sphere case matches R^2 = R0^2 - 4 M gamma t within 1% in radius; the snapshots
voxelize through the virtual experiment at h = 4 um and pass through D1 and the evaluator.
Full verification (convergence, junction angles, MacPherson-Srolovitz) is T1v.

**Budget.** 2 hours of runs; implementer Fable 5.2 (complex step, D-N18 and D-N26).
**Stop rule.** If the Voronoi cluster cannot run without topology changes, ship the other four
geometries and log it.

## O1: cubic symmetry fix (side task from D-N22)

**Goal.** Fix `ggm.orient.cubic_symmetry_quats` and measure whether the bug changed the Anneal0
segmentation and the mesh gate results. **Judging rule.** Test proves the group is closed and
misorientations never exceed 62.8 degrees; Anneal0 re-voxelized with the fix is compared with
`data/anneal0_4um.npz` (grain count, split and merged grains, changed and boundary voxels).
Identical labels: merge. Any change: rerun the MR4 and MR6 gates on the new volume and report
to the owner before merging.

## T1v: verification of T1

**Goal.** Establish that the T1 front tracker is accurate enough to be groundtruth.
**Deliverables** (`scripts/boundary_motion/t1v/`, tests, `findings_t1v.md` with convergence plots
before tables; tracker fixes in `python/ggm/motion/fronttrack/` if needed):
1. G-sim on every T1 geometry: closed forms (sphere, cylinder, tricrystal travelling wave,
   quadruple-point flow map, power diagram) within 1% in radius or position; 120-degree
   junction angles within 2 degrees under equal-energy curvature flow (tricrystal, and the
   four-grain and Voronoi cases run under curvature flow); volume drift under 0.1% where volume
   is conserved; first-order convergence or better in time step and in mesh size.
2. MacPherson-Srolovitz per grain under curvature flow (dV/dt = -2 pi M gamma (L - E/6)) on the
   four-grain and Voronoi cases within a stated tolerance, L and E measured on the mesh.
3. Unequal M or gamma per face exercised once (Herring balance at a junction).
4. N37 follow-up (accepted by the coordinator): independent per-face speeds on curved faces,
   for example a Voronoi cluster under M gamma kappa + c_ij with random c_ij, run for at least
   5 states without folding; report whether it can join the bed.
5. Triangle quality: report the minimum and fix it if it limits accuracy.
**Judging rule.** Items 1-3 pass on every gated geometry; item 4 succeeds or is logged with its
failure; every run stays under a few minutes. **Budget** 2 hours of runs; implementer Fable 5.2.
**Stop rule.** If a geometry cannot meet G-sim, drop it from the bed and log it.

## D1: swept volume per face with area estimators

**Goal.** Face-mean normal displacement from voxel labels alone (D1) with face-area
estimators (D2), scored on the T0 flows and T1 geometries.
**Deliverables** (new `python/ggm/motion/direct_d1.py`; leave `estimators.py` as the I0
reference; scripts `scripts/boundary_motion/d1/`): net and gross swept volume per face; area
arms: naive voxel-face count, isotropic Crofton factor, per-face orientation-corrected count
(L1 factor from a fitted face normal), intercept/marching-cubes style area, smoothed indicator;
an error study at h = 4 and 2 um over the beds, with error against R/h and v dt / h.
**Judging rule.** Every arm scored by the I0 evaluator with bootstrap intervals over faces and
seeds (random sub-voxel placements); the best arm named per regime; G-bias on the zero-motion
and translating-plane beds (mean signed face displacement within two standard errors of the
groundtruth) for the best arm; whole study under 30 minutes. The head-to-head with mesh
differencing is R1's job (D-N38). **Budget** 2 hours of runs; implementer Opus.

## D3: integral-invariant curvature

**Goal.** Face-mean curvature from voxel labels by the integral invariant
V(r) = (2 pi/3) r^3 - (pi/8) kappa r^4 + O(r^5) (kappa = k1 + k2, D-N23).
**Deliverables** (new `python/ggm/motion/direct_d3.py`; scripts `scripts/boundary_motion/d3/`):
kappa per boundary voxel and per face at ball radius r (sub-voxel ball weights or
supersampled counts), with the next-order correction where it helps; an error study over
T0 shapes and T1 geometries at h = 4 and 2 um, sweeping r/h and R/h.
**Judging rule.** Face curvature error (bias, RMS, relative, intervals) reported over R/h and
r/h; the measured scaling of the error with r and h compared with the analytic expectation
(bias ~ r^2 terms, noise ~ h^2 / r^3 or as derived); best r per R/h named; under 30 minutes.
The head-to-head with mesh Monge-patch curvature is R1's job (D-N38). **Budget** 2 hours of
runs; implementer Opus.

## Carried over from the v1 plan and its working doc (2026-11-30)

The branch `boundary-motion-plan` is already contained in this track (4ed2f71, 0f1e878), so
nothing is merged; this section maps what its working doc ("Boundary motion: plan and
decisions", https://claude.ai/artifact/QAGM9NGTZ7Q5FmtMaA8QNH) left open onto v2 steps
(decision D-20261130-N54).

| v1 item | v2 home | status |
|---|---|---|
| gap 1: registration by model residual, joint fit of transform and modes (doc 10.2-10.3) | R4 gains arm "joint fit" (transform and mixture fitted together), scored after M1 like the other arms | added to R4 |
| gap 2: end checks, no rigid motion left in the residuals; triple-line Frechet near the largest normal displacement | G-reg gains "residual rigid motion zero within its error"; the Frechet check goes to R3 (junctions) and E1 | added to R4, R3, E1 |
| gap 3: lag analysis to separate scatter from noise and steady from diffusive motion (doc 7) | assumption A4 (long-time smoothness, lag analysis) and the simulator's short-time fluctuation knob | already in v2 |
| gap 4: pooled intervals assume constant velocity; fit each interval and compare | M1 and E1 report per-interval fits beside the pooled fit | added to M1, E1 |
| gap 5: censoring, vanished boundaries bias toward slow velocities without a survival term (doc 8) | M1 survival term, fed by groundtruth events (T2) and flagged events in the data | already in M1; T2 must record vanish events |
| gap 6: "end to end" means two things | "joint fit" = registration and modes fitted together on meshes or voxels; "direct fit to raw images" = topic 2 | naming fixed here |
| B0 approve v1 plan | superseded by D-N8 (v2 approved) | closed |
| B1 unit of analysis: faces | v2 makes faces against patches an experiment (M1); faces stay the working unit until M1 decides | open until M1 |
| B2 rotation anchor: lattice orientations of matched grains | R4 arm "lattice anchor" beside the shape-only arms; recommended in v1 | added to R4 |
| Q0 Anneal1-5 source | D-N20, at E1 | open (Frankie) |
| Q1 same scans as Bhattacharya 2021? (layer spacing says yes; 5.6 um triangles vs 2.3 um voxels and grain counts differ) | decides whether the replication at the end compares data or only methods | open (Frankie) |
| Q2, Q3 cylinder exterior inside (radius about 497 um, edge wanders +-40 um, centre drift under 0.1 um per layer, layers 22-45 about 15 um narrower and noisier); no fiducial or end face, axial shift from the grains | inputs to T3 (Anneal0-seeded simulator) and R4 (6-DOF registration: the cylinder fixes 4, the grains the rest) | recorded |
| Q4 reanalysis only or new scans | P0 | open (Frankie), not needed before P0 |
| Q5 use the published 2021 archive for a cross-dataset run | after E1 | open (Frankie) |
| Q6 code location | python/ggm/motion/, scripts/boundary_motion/ | done |
| design facts: faces as unit; d = -(signed distance to the same boundary in the next state), the same sign as D-N23; mixture of modes plus broad background plus outlier component by EM; noise budget mesh 1.29 um from voxel boundary against about 3 um per interval; the 2021 study used whole-voxel translation, no rotation, unsigned velocity; tests: isotropy, network coupling against a shuffle null, raw-image fit; never rank a method by a velocity-curvature statistic | M1 model, R4, E0/E1 tests; the ranking rule is a standing rule of v2 | recorded |

## R1: mesh baseline and head-to-head

**Goal.** The reconstruction baseline: the production mesher on virtual-experiment voxels of
the T0 and T1 beds, face displacement by mesh-to-mesh signed distance, curvature by the
Monge-patch (jet fitting) estimator ported from the original analysis code, scored by the
evaluator; then the head-to-head with D1 and D3 deferred to R1 by D-N38.
**Deliverables** (new `python/ggm/motion/recon_r1.py`, scripts `scripts/boundary_motion/r1/`):
1. Mesh each measured state with the production arm (D-N4; binary
   `/Users/sfli/Research/GrainGrowth/build/mesher/xdm_mesh`, read-only; see the repo's mesh
   loop scripts for how inputs are written) or, if the mesher cannot run on small synthetic
   boxes in minutes, a documented stand-in (marching cubes on the labels) with the reason logged.
2. Per-face and per-patch signed normal displacement between consecutive meshes, signs per
   D-N23 (old design fact: d = -(signed distance to the same boundary in the next state)).
3. Monge-patch curvature ported from `XDM_Monge.h` / `GrainCurvatureEst.h` (originals in
   /Users/sfli/Research/IceNine/XDM++/mesh/XDM_Mesh/, read-only) to Python (CGAL's
   Monge_via_jet_fitting logic: local quadric or cubic fit in a principal frame).
4. Error maps over R/h and v dt / h on T0 flows and shapes and T1 geometries (including the T1v
   driven Voronoi cluster) at h = 4 and 2 um, and the head-to-head table against D1 (l1local,
   l1face, smooth arms) and D3 (off arm, r = 2-3 h) on the same beds, seeds and lags.
**Judging rule.** Baseline numbers fixed (face displacement RMS/bias, face curvature RMS/bias,
surface distance mean/p95, with intervals) on every bed; the head-to-head names the better
family per regime for displacement and for curvature; the plan's two early hypotheses (D1 with
D2 beats mesh differencing for face-mean velocity at v dt near one voxel; D3 beats Monge-patch
curvature at R/h under 8) are each confirmed or refuted with intervals. Whole study under an
hour. **Budget** 2 hours of runs; implementer Opus.

## D4: Eulerian level-set estimators

**Goal.** kappa and v on the grid without a mesh: per grain a smoothed indicator or signed
distance phi, kappa = div(grad phi/|grad phi|) (sign per D-N23), v = -(d phi/dt)/|grad phi| in a
narrow band, averaged per face. **Deliverables** (new `python/ggm/motion/direct_d4.py`,
scripts `scripts/boundary_motion/d4/`): the estimator with an explicit smoothing scale, an error
study over the T0 and T1 beds at h = 4 and 2 um sweeping the scale, compared with D1 and D3 at
their recommended settings. **Judging rule.** Scored by the evaluator with intervals over R/h,
v dt / h and smoothing scale; best scale named; measured error scaling compared with the
error-model expectation; behaviour at triple junctions reported; under 30 minutes.
**Budget** 2 hours of runs; implementer Opus.

## T2: intermediate simulator (threshold dynamics)

**Goal.** 100 to 500 grains with per-pair mobility and energy drawn from a property model,
topology changes allowed, groundtruth in the I0 format (D-N10: multiphase threshold dynamics,
FFT first, local real-space kernel if FFT is not needed or too slow, level set as fallback).
**Deliverables** (new `python/ggm/motion/t2/`, scripts `scripts/boundary_motion/t2/`, tests):
1. Multiphase threshold dynamics (Esedoglu-Otto style for arbitrary surface tensions and
   mobilities) on a grid 4 to 8 times finer than h, 128^3 at the measurement scale target;
   seeds from Voronoi or Laguerre, orientations from a texture, M and gamma from
   `ggm.motion.properties` (classes over misorientation).
2. Groundtruth per snapshot: fine labels, per-face area, mean normal velocity and curvature
   (from the fine fields, with their error measured by a refinement study), grain volumes and
   rates, events (faces and grains that vanish), property model in the header.
3. Snapshots at intervals giving v dt / h near 1 at h = 4 um.
**Judging rule (G-sim for T2).** At 100 to 500 grains: MacPherson-Srolovitz per grain within a
stated tolerance; equal-energy junction angles near 120 degrees (stated tolerance at the grid
resolution); convergence of face velocity and curvature groundtruth under grid refinement with
a stated error; volume conservation; parabolic growth (mean R^2 linear in t) and a stable size
distribution over the run for the isotropic case; each run at most 30 minutes, never hours;
unequal mobilities shown to change face velocities as assigned. **Budget** 3 hours of runs;
implementer Fable 5.2 (complex step). **Stop rule.** If threshold dynamics cannot meet the
junction or refinement clauses in budget, report the measured errors and propose the level-set
fallback rather than continuing.

## R2: trade-off sweep (smoothing scale x assumption sets)

**Goal.** Map the trade-off between discretization and reconstruction error in surface,
curvature and velocity space, per assumption set A1-A6 of the plan, and settle the error-model
hypothesis that position and curvature have different optimal smoothing scales
(s*_x ~ h^(2/3) kappa^(-1/3), s*_kappa ~ h^(2/5) kappa^(-3/5)).
**Deliverables** (new `python/ggm/motion/recon_r2.py` or extensions of `recon_r1.py` in a
backward-compatible way, scripts `scripts/boundary_motion/r2/`): mesh-based arms with an
explicit smoothing scale s (surface fairing: Laplacian, Taubin; the mesher's own smoothing;
Monge fit radius tied to s), each assumption set as an arm alone and in combination (A1
smoothness, A2 curvature smoothness per face, A3 junction handling as available, A4 lag
analysis where states allow, A5 volume consistency, A6 label noise injected); the R1 open items
(one mesh initialisation for all states, ray-arm smoothing scale tuned, Monge neighbourhoods
bounded to the face); the D-family best settings (D1 l1local/l1face, D3 off, D4 ind corr 1.5 h /
ind norm 1 h) as references on the same beds; the anisotropic 2.3 x 2.3 x 4 um measurement as a
sweep axis (D-N12), its extra bias reported as the difference from cubic.
**Judging rule.** For each arm, error maps over R/h and v dt / h and the Pareto front of surface
error against curvature error; the measured optimal s for position and for curvature with
intervals, compared with the predicted exponents (the hypothesis H "two optimal scales" settled
either way); the anisotropic extra bias measured; under 2 hours of compute, no run over 30
minutes. **Budget** 2 hours of runs; implementer Opus.

## R3: junction estimators

**Goal.** Triple-line and quadruple-point position and velocity from measured labels, and
junction-aware face means (the network floor of 2e-4 to 6e-4 per um found by D3 and D4).
**Deliverables** (new `python/ggm/motion/junctions.py`, scripts `scripts/boundary_motion/r3/`):
arms A3a (junction lines as sharp features of the mesh, as the mesher writes them), A3b (120
degree dihedral constraint, equal energies), A3c (smooth curve and point fits), and a voxel-based
arm (lines where three labels meet in the label field, smoothed); junction velocity by matching
lines between states; a junction-aware face mean for curvature and displacement (extrapolation
to the whole face, or truth restricted to what the estimator sees, compared).
**Judging rule.** Junction position and velocity errors (mean, p95, intervals) on the T1
tricrystal, four-grain, Voronoi and driven Voronoi cases at h = 4 and 2 um, plus T1v's unequal-
energy tricrystal for A3b's bias; best arm named per case; the junction-aware face mean's effect
on the network floor reported for D3, D4 and the mesh; under an hour of compute. **Budget**
2 hours of runs; implementer Opus.

## D5: parametric band fit per face

**Goal.** Per face, fit a low-order surface plus a displacement (and curvature) directly to the
voxel labels in a band around the face, with an error bar from the fit itself.
**Deliverables** (new `python/ggm/motion/direct_d5.py`, scripts `scripts/boundary_motion/d5/`):
per face a local frame (from the labels), a quadric (or constant-curvature) height model whose
sub-voxel offset and curvature are fitted to the two-label occupancy of the voxels in a band
(likelihood of the partial-volume or centre-point labels given the surface), jointly over two
states for displacement; calibrated per-face uncertainties; junction-aware handling (mask or
truncate the band near third grains, per R3). **Judging rule.** Scored by the evaluator like the
other arms on the T0 and T1 beds at h = 4 and 2 um (same beds, seeds and lags as D1, D3, D4,
compared on equal coverage); per-face error bars calibrated (coverage of nominal 68% and 95%
intervals within 5 points, z-score spread near 1); cost reported; under an hour of compute.
**Budget** 2 hours of runs; implementer Opus.

## S1: synthesis of phase 2

**Goal.** Name the estimator arms carried forward to M1, T3 and E0/E1, per regime of R/h,
v dt / h, noise and voxel shape, from the phase-2 results (D1, D3, D4, D5 negative, R1, R2, R3),
and state what is unresolved.
**Deliverables** (`scripts/boundary_motion/s1/`, `docs/boundary_motion/findings_s1.md` via the
loop, results `results/s1_*`): one regime table for face displacement, one for face curvature,
one for junctions, built from the committed CSVs on equal beds, seeds, lags and coverage where
the steps allow, and new paired runs only where two candidate arms were never compared on the
same faces (keep these small); a recommended default pipeline for Anneal0-like data (R/h near 7,
v dt / h near 1, 4 um cubic and 4 x 2.3 x 2.3 um voxels, label noise as measured by E0 later);
the open items that M1 inherits (junction-aware face means, label noise robustness, anisotropic
D3/D4).
**Judging rule.** Every recommended arm is backed by a paired comparison with intervals from a
merged step or from S1's own runs; regimes where no arm is clearly better are named as ties; no
selection on data the recommendation is then scored on without saying so; a decision entry names
the arms taken forward. Under an hour of compute. **Budget** 1 hour; implementer Opus.

## R4: registration arms

**Goal.** Recover an imposed rigid motion between two states from the voxel labels (and lattice
orientations), well enough that registration error does not dominate face displacement.
**Deliverables** (new `python/ggm/motion/register.py`, scripts `scripts/boundary_motion/r4/`):
arms from the v1 plan (PLAN_v1_data_first.md, BM2) plus the carried-over ones:
R0 the 2021 method (whole-voxel translation minimizing mean voxel disorientation or label
mismatch), R1 R0 with sub-voxel refinement, R2 R1 plus rotation, R3 cylinder exterior for four
freedoms and label mismatch for the axial rotation psi and shift h, R4 R3 then least squares on
face displacements (2 x 2 solve), R5 R4 with the rotation fixed by lattice orientations of
matched grains (v1 B2), and the residual-rigid-motion check (v1 gap 2: after registration the
face displacements carry no rigid component within its error). The joint fit of transform and
modes (v1 gap 1) waits for M1 and is not part of R4.
Beds: T1 and T1v geometries and a T0 shape, plus a cylinder-bounded bed resembling Anneal0
(radius about 497 um scaled to the box, no fiducial, curvature-driven or driven motion inside),
with imposed rigid motions (translations up to +-4 voxels, rotations up to a few degrees about
the axis and small tilts) through `vexp` (rigid_rotvec_deg, rigid_shift), at h = 4 um cubic and
4 x 2.3 x 2.3 um; grain orientations from `properties` for R5.
**Judging rule (G-reg, restated by Frankie on 2026-11-30, D-N97: judged on many-grain,
roughly isotropic beds; small box networks reported, not gated).** The best arm recovers the
imposed rigid motion within 1 um and 0.05 degrees on every gated bed; the residual-rigid-motion check detects a deliberately left residual of
0.5 um and passes at zero; face-displacement error after registration within 10% of the error
with exact registration; under an hour of compute. **Budget** 2 hours of runs; implementer Opus.

## T1g: generalized balanced power diagram bed (N37 revisited)

**Goal.** A network bed with many more degrees of freedom than the 8-number power-diagram law of
N33/N37, exact at every time, with curved faces, junctions consistent by construction and
non-uniform motion along each face, as Frankie asked on 2026-11-30.
**Method (from the literature).** Generalized balanced power diagram (GBPD, also called the
anisotropic power diagram): grain i owns x where (x - s_i)^T A_i (x - s_i) - w_i is smallest,
with seed s_i (3), weight w_i (1) and a symmetric positive-definite matrix A_i (6), 10 parameters
per grain; faces are quadric patches and cells may be non-convex; it reduces to Laguerre (power)
cells for A_i = I and to Voronoi for equal weights. It is used to model curved polycrystal
boundaries (Petrich et al., Front. Mater. 2021, fitted to 3DXRD data; Jung and Redenbach 2023;
Ballani 2026) and as a dynamic grain model with time-varying parameters (Alpers, Fiedler,
Gritzmann, Klemm, Phil. Mag. 2023). Dynamic Laguerre models with moving seeds and weights go
back to Telley, Liebling and Mocellin (1992-1996) and Weisz-Patrault et al. (2020).
**Deliverables** (new `python/ggm/motion/gbpd.py`, scripts `scripts/boundary_motion/t1g/`):
prescribed smooth trajectories s_i(t), w_i(t), A_i(t) (random, seeded, with a short-time
fluctuation knob per the plan's A4); exact labels at any point; groundtruth per state in the I0
format: per-face displacement and velocity from the implicit-function derivative
v_n = -(dphi_ij/dt)/|grad phi_ij| integrated over each face, face curvature from the quadric,
patch values on a fine mesh of each face, triple lines and quadruple points with velocities,
grain volumes, events; 9 to 30 grains in the 256 um box with v dt / h near 1.
**Judging rule.** Exactness checks: labels from the formula against a fine-mesh inside test
(volume within 0.1%), face displacement from the velocity integral against swept volume between
states (within 1%), curvature against the cotangent operator on the fine mesh (within 1%);
degrees of freedom shown in use: a per-grain law with 10 parameters fitted to all but one face
fails to predict the held-out face speed by more than the T1v driven cluster's margin, and faces
show along-face speed variation; runs in minutes; D1, D3 and the mesh pipeline run on it through
the evaluator. **Budget** 2 hours; implementer Opus.

## M1: mobility and character recovery (headline metric)

**Goal.** From the voxel snapshots alone (virtual experiment at h = 4 um, S1 default pipeline),
recover the property model that generated them: reduced mobility M gamma per misorientation
class (general, low angle, twin) on the T2 anisotropic run, and the per-grain or per-face law on
T1v and T1g where the truth is exact. Inputs: T2 states in `runs/t2/aniso` (5 states, 498 to
104 grains), T1v driven cluster, T1g GBPD bed, T0 shapes for curvature checks.
**Deliverables** (`python/ggm/motion/m1/`, `scripts/boundary_motion/m1/`, tests):
1. The mixture model of the analysis: per face, v = M gamma kappa + noise, with class modes plus
   a broad background (outlier) component; fitted by EM or a robust likelihood on estimated
   displacement (D1 l1local and mesh lap ray, the latter with a ray-length cap, N103) and
   curvature (D3 off r 2 h with the mesh taubin companion).
2. Errors-in-variables: curvature noise from the S1 error model enters the fit (no plain
   regression of v on a noisy kappa, which biases M low).
3. Survival term (v1 gap 5): faces that vanish within an interval are censored, not dropped,
   using the T2 events; report the bias with and without it.
4. Faces against patches (B1): the same fit with faces split into patches; report which unit
   recovers the classes better at equal data.
5. Per-interval fits beside the pooled fit (v1 gap 4).
**Judging rule (headline, reported per class).** On T2: (a) class ratios M gamma(class) /
M gamma(general) within 10% of assigned (T2's own truth reproduces these to 1%, N109); (b) the
absolute M gamma per class within 15% of the T2 groundtruth fit (truth v against truth m kappa,
which reads about 9% above assigned, N109), and the gap to assigned reported separately so the
simulator bias and the estimator bias are kept apart; (c) the background component absorbs
injected outlier faces (5% with random velocities) without moving (a) by more than 3%; (d) the
survival term reduces the bias on short-lived faces, shown with T2 events. On T1v and T1g: the
recovered per-grain law predicts held-out face displacements no worse than 1.5 times the D1
estimation error. Bootstrap over grains (faces of one grain are correlated); equal states,
placements and seeds across arms; a difference under 3% is a tie. **Budget** 2 hours of runs;
Opus implementer. **Stop rule.** If (a) fails because the estimators cannot resolve curvature on
T2 faces (D3 needs 2 r <= R), report which faces are in regime and fit only those, stating the
coverage.

## M1b: curvature scale, coverage and survival for mobility recovery

Chosen by the loop after Frankie told it on 2026-12-03 to make these decisions for this thread
(D-20261130-N116). M1 recovered class ratios but absolute values inherited D3's low scale
(0.77-0.86), only 12% of face intervals had a curvature, the 3 h ray cap truncated fast faces,
and the survival term overshot (N111-N115).
**Blind design.** Every calibration and design choice below is fixed on exact beds only (T0
analytic shapes, T1v driven cluster, T1g); T2 is run once with the frozen design, after the code
and the frozen configuration are committed (the commit order is the evidence).
**Deliverables** (extend `python/ggm/motion/m1/`, scripts `scripts/boundary_motion/m1b/`):
1. Curvature indicators: (i) D3 off r 2 h; (ii) D3 off r 1.5 h; (iii) a face-mean curvature
   from the face mesh by the rim identity (the integral of kappa n over a face equals a boundary
   integral of the conormal, N23 signs), which needs no ball free of a third grain; (iv) the
   mesh taubin interior mean. Calibrate each indicator's scale against truth as a function of
   R/h and face size on T0 and T1v only; report the calibrated scales.
2. Mixture + errors-in-variables with three or more indicators, the reference loading set by
   the exact-bed calibration (not by assuming one indicator is unbiased); area weights in the
   fit; bootstrap fit flags checked.
3. Mesh ray arm: replace the fixed 3 h cap by rejecting only rays that reach a different piece
   of the same grain pair (wrap-around or split faces); verify on T1g wrap-around faces and on
   fast T1v faces that displacement slopes against truth stay within 0.98-1.02.
4. Survival: a grain-level term (MacPherson-Srolovitz rate from the grain volume at k-1 and its
   vanishing time, with mean width and triple-line length from the mesh), checked on T2 truth
   events only after the design is frozen; the M1 constant-rate face term reported beside.
5. Same reporting as M1: per class, per interval and pooled, matched-row truth, coverage.
**Judging rule.** On T2 aniso, with the frozen design: (a) class ratios within 10% of assigned,
with the 95% interval inside 15%; (b) absolute M gamma per class within 15% of T2's truth fit on
matched rows, simulator bias reported apart; (c) at least 40% of face intervals (and 60% of the
general class by area) carry a usable curvature; (d) 5% of rows per placement injected as
outliers move the ratios by at most 3%; (e) the survival term brings short-lived faces within
15% of the truth on those faces; (f) displacement arms judged on displacement against truth
only (standing rule), never on class ratios. Held-out law checks are reported, not gated (T1g's
own floor exceeds the M1 margin, N115). Bootstrap over grains; ties under 3%. **Budget** 2.5
hours of runs; Opus implementer. **Stop rule.** If the rim-identity curvature cannot reach
calibrated scale within 10% on T0/T1v small faces, report it and run with D3 r 1.5 h as the
coverage arm, stating the coverage reached.

## M1c: fit model, piece rule and survival timing

Decided by the loop (Frankie delegated decisions for this thread on 2026-12-03), D-20261130-N122.
M1b reached 99.96% curvature coverage with the rim identity, but (a) and (b) failed because the
mixture-EIV likelihood overshoots: truth displacement through it reads +20% (general) while a
rim de-attenuation with the frozen noise model or a noise-free mixture reproduces the matched
truth within 5%; D3 and taubin read 0.74-0.88 of truth on T2 and their errors correlate; the
piece rule is skipped when one side has a single piece; the survival term used oracle vanishing
times (N119-N121).
**Blind design.** As in M1b: all choices fixed on exact beds (T0, T1v, T1g) and on truth
displacement through the fit (no estimated T2 displacement, no T2 class fits) before the frozen
configuration is committed; T2 scored once on fresh placements 11, 12, 13 (spares 14, 15, used in
order on a failure, decided before any fit).
**Deliverables.**
1. Fit model diagnosed and fixed on T1v and on T2 truth displacement with T2 truth curvature
   withheld from the design (only the rim indicator and the frozen noise model): candidates (i)
   rim de-attenuation (regression calibration) with the frozen size-dependent noise model plus
   a robust background, (ii) the mixture-EIV with a size-dependent latent prior. Pick the one
   whose truth-displacement fit is within 5% of the matched truth on T1v and on T2 truth rows;
   D3 and taubin dropped as indicators unless re-calibrated for interior-sampling bias.
2. Piece rule: apply the mutual match whenever either side has more than one piece, plus a
   far-landing guard (centroid-distance sanity check); tests for 2-to-1 and 1-to-2; verify on
   T1g single-piece cases and fast T1v faces (slope 0.98-1.02).
3. Survival timing: the vanishing time bracketed in (t_{k-1}, t_k] (midpoint or likelihood over
   the bracket), never the truth time; a face-level term for faces that vanish while both grains
   survive (shrinking-face model from the face area at k-1), or report that none works.
**Judging rule.** As M1b (a)-(f), with (b) against the matched-row truth, (e) on strictly paired
rows, and in addition: (g) the chosen fit model reproduces the matched truth within 5% per class
when fed truth displacement. **Budget** 2 hours of runs; Opus implementer. **Stop rule.** If no
candidate meets (g) on T1v, stop before T2 and report.

## D6: grain-level MacPherson-Srolovitz mobility

Decided by the loop (Frankie delegated decisions for this thread on 2026-12-03), D-20261130-N128.
M1, M1b and M1c are closed as the documented M1 result, not passed: coverage and displacement
are solved (rim curvature on 99.9% of face intervals, mesh piece ray slope 1.003), and the
remaining error is the curvature model (absolute about +-8%, twin ratio about 15% low, moving
by about 10 points between voxelization realizations of the same faces). D6 estimates mobility
without local curvature, as an independent cross-check.
**Method.** Per grain, dV/dt = -M gamma (2 pi L - pi E / 3) (kappa = k1 + k2, N23), with V from
voxel counts (or the mesh), the mean width L and the triple-line length E from integral
geometry on the voxel labels or the mesh, averaged over the interval (trapezoid of the two
states; report the bias against the instantaneous form on T2 truth). One effective M gamma per
grain; class mobilities from a grain-composition regression (each grain's rate as the
area-weighted mix of its faces' classes, non-negative least squares, robust loss).
**Blind design.** L and E estimators and the regression are fixed on exact beds (T0 spheres and
caps, Kelvin cells or T1v grains, T1g grains) and frozen before scoring on T2; T2 is scored once
on a fresh placement set (placements 21, 22, 23; spares 24, 25).
**Judging rule.** (a) L and E on exact shapes within 3% at R/h at least 5; (b) per-grain
effective M gamma on T2 (grains of at least 5 h radius, not touching vanishing in the interval)
within 15% of the same grains' truth MS fit, median and area-weighted RMS reported; (c) class
mobilities from the composition regression with ratios within 15% of assigned and absolute within
20% of the T2 truth fit, reported beside M1c; (d) vanishing grains: the MS term with bracketed
timing reported (no oracle times). Bootstrap over grains; ties under 3%. A new T2 realization is
not required here (D6 does not use the M1 reference), but the shared-microstructure caveat is
stated. **Budget** 1.5 hours of runs; Opus implementer. **Stop rule.** If (a) fails, report and
stop before T2.

## H1: held-out test on a new T2 realization

Decided by the loop (Frankie delegated decisions for this thread on 2026-12-03), D-20261130-N134.
Every M1, M1b, M1c and D6 score so far used sub-voxel placements of the same five T2 states, so
the M1 bias bands carried forward (N128: absolute within +-10%, twin ratio low by about 15%, no
survival term) have never had a held-out test (reviews of M1c and D6).
**Method.** Run the anisotropic T2 simulation with a new seed (same property model, grid and
schedule as the scored T2 run; `run_t2.py aniso` with a seed never used before), then rescore
the frozen M1c configuration and the frozen D6 configuration unchanged on placements of the new
states. No code or configuration change between the frozen commits and the scores, except
plumbing for the new input path; any fix needed to run is reported and kept minimal. D6 (b)
also reports the truth-operator sweep (quad + c4, quad + c3, quad + c2, q2 + c4, q2 + c2).
**Judging rule (held-out).** (h1) the new T2 run meets the G-sim physics clauses it met before
(MacPherson-Srolovitz, angles, class mobility contrast); (h2) the M1c headline on the new
states falls inside the carried bands: absolute M gamma within +-10% of the new matched-row
truth per class, twin ratio between -25% and -5% of assigned, low-angle ratio within +-10%;
(h3) the M1c clauses (a), (b), (d), (f), (g) graded as in M1c, reported beside the old scores;
(h4) D6 (b) median and RMS on the new states with the operator sweep. If (h2) fails, the bands
are revised from the two realizations together and say so. **Budget** 1.5 hours (simulation
about 45 minutes, scoring about 30 minutes); Opus implementer. **Stop rule.** If the new T2
run fails a physics clause it passed before, stop and report before scoring.

## T3a: Anneal0-seeded simulator (T3, part 1)

Decided by the loop (Frankie delegated decisions for this thread on 2026-12-03), D-20261130-N140.
T3 in the full plan is "T2's method started from the measured Anneal0 grains and orientations,
mobility from misorientation, the full Ni volume, full pipeline end to end; errors at Ni
conditions; G-cost". It is split in two: T3a builds and verifies the simulation and writes its
states; T3b scores the frozen pipeline on them blind. Inherited from H1 (N139 and its review):
the bands are the spread of two point estimates, the twin class is unresolved, the variance
between realizations exceeds the bootstrap intervals, and the T2 twin band may not transfer.
**Start state.** `data/anneal0_4um.npz` (70 x 307 x 336 at 4 um, 2,431 labels, 53% label 0).
Cylinder mask from rows Q2/Q3 of "Carried over" (radius about 497 um, edge wander +-40 um,
layers 22-45 narrower and noisier); unindexed voxels inside the mask filled from the nearest
grain (report the filled fraction); grains below a stated size dropped and reported. Upsample
to the simulation grid with a smoothing that does not move boundaries by more than h/4.
**Method.** T2's multiphase threshold dynamics, non-periodic: the cylinder exterior is a fixed
phase with neutral wetting (grain-wall energy equal for all grains, so boundaries meet the wall
at 90 degrees) and no motion. M and gamma from the T2 property model (`t2_property_model.json`,
classes over misorientation) with the measured orientations. Grid: first a cost probe, then the
finest grid that meets G-cost (each run at most 3 hours and 8 GB on the Mac, run alone):
the full volume at 2 um, or a stated sub-volume at 1 um. The choice and its reasons are
reported.
**Realizations.** A: measured orientations. B: the same start geometry with orientations
permuted among grains (seed 51; seeds 11-13, 21-23, 31-33, 41-43 are used). C (only if budget
remains): equal M and gamma, the network counterfactual of the earlier analysis (test 4).
**Deliverables.** Code in `python/ggm/motion/t3/` reusing `t2/`, scripts in
`scripts/boundary_motion/t3/`, tests. Per run at least 5 states at intervals giving v dt / h near
1 at h = 4 um; groundtruth in the I0 format (labels, per-face area, mean v and kappa, grain
volumes and rates, events, property model); the virtual-experiment volume at h = 4 um
(centre-point sampling, the measured label format) per state. Runs under `runs/t3a/`.
**Judging rule.** (t1) start-state report: grains, filled fraction, class fractions by face count
and area for A and B (twin, low angle, general), against T2's 1.3-2.5% twin pairs.
(t2) physics clauses at the chosen grid as in T2: junction angles near 120 degrees on an
equal-energy check, Herring bins, class slopes over assigned within 10%, volume conservation
under 0.1% inside the mask, the wall fixed and contact angles near 90 degrees.
(t3) groundtruth error from a refinement study on a sub-box (grid against half grid) for
displacement, velocity and curvature, beside T2's 14-31% / 29-34% / 19%.
(t4) G-cost met, with wall time and peak memory per run.
(t5) grain count stays at or above 100 in the scored region over the states.
**Budget** 5 hours of runs; Opus implementer. **Stop rule.** If no grid of 2 um or finer meets
G-cost on a region holding at least 300 grains, stop after the cost probe and report the options
(coarser grid with its truth error, smaller region, or a local real-space kernel).

## T3b: frozen pipeline on the Anneal0-seeded states (T3, part 2)

Decided by the loop (Frankie delegated decisions for this thread on 2026-12-03), D-20261130-N146.
T3a states (findings_t3a.md) for A (measured orientations, twin faces 12% by count), B (orientations
permuted, T2-like composition) and C (equal M and gamma) on the full volume at 2 um. The T3a
review found the frozen M1c and D6 scripts cannot run unchanged at this size: they rebuild the
virtual experiment from states with T2-only paths, and `direct_d1._grain_gradients` keeps a
full-volume gradient per grain (about 136 GB at state 0).
**Phase 1, runnable (committed before any T3a measurement).**
1. Memory refactor: per-grain padded bounding boxes in `_grain_gradients` and anything else
   holding per-grain full volumes. Bit-identity test on a T2 placement (and an H1 placement)
   against the current code.
2. Wrapper for T3a states: state paths, label 0 as exterior (never a grain, no faces on the wall
   counted as grain boundaries), placements from the measured 4 um grid offset (3 placements
   plus 2 spares, fixed in a config). Mesher timeout set from a timing smoke test.
3. Smoke test only on a throwaway: the T3a refinement sub-box states or a new small run with seed
   61. Never on A, B or C.
4. Grader and frozen config committed: what is scored, truth definition, state window, bands.
   Record the measurement start time in the run directory.
**Phase 2, scored (no grader or config edits after the first measurement).**
- States 1 to 5 as the five-state sequence; interval 0-1 reported separately (state 0 still
  relaxing).
- Primary: class-mean M gamma (twin, low angle, general) and the twin/general and
  low-angle/general ratios from the frozen M1c headline, against the simulation's own truth-fit
  slope per class on the same faces and states (m_fit in `t3a_*_mobility.csv`). Secondary,
  informational: against assigned, with the truth's own bias (1.04-1.13) beside it.
- C as the null: C's truth-fit slopes split by A's class labels give the scheme's geometric
  per-class bias; the estimated A/C class ratios are reported (the bias cancels there).
- D6: per-grain median as a whole-grain cross-check, error over assigned mobility; no RMS band.
- The A-vs-B spread is reported as the variance between realizations.
- Cheap truth check: rerun the T3a 1 um refinement sub-box, coarsen its states to 2 um and
  re-measure the truth, to separate truth-measurement error from trajectory divergence.
**Judging rule.** (b1) runnable: bit-identity holds, the smoke test completes under the timeout
and memory 8 GB per process. (b2) A: absolute class-mean M gamma within +-10% of truth-fit per
class, twin ratio within +-20%, low-angle ratio within +-10% (N139 bands). (b3) B, the same bands.
(b4) C null: estimated class ratios by A's labels within +-10% of C's truth-fit ratios.
(b5) D6 median within +-10% (informational). Bands against assigned are informational only.
**Budget** 5 hours (refactor and smoke test about 2 hours, scoring about 3); Opus implementer.
**Stop rule.** If the refactor breaks bit-identity, or the smoke test cannot complete in 8 GB
and the timeout, stop before any T3a measurement and report.

## X1: locate the absolute-scale bias (diagnostic, post hoc)

Decided by the loop (Frankie delegated decisions for this thread on 2026-12-03), D-20261130-N152.
T3b (findings_t3b.md) kept the class ratios within 0.2-3.5% but read every absolute class
mobility 8-12% below the read-back truth-fit; the review decomposed it post hoc into row
selection about 0 +- 2%, truth definition 4-6% (interval displacement against the 50-min
rate-window velocity) and curvature model 3-7% (`rc_hom_broad` on calibrated rim curvature). The
N139 bands were set against matched-row truth, and N146 moved them to the read-back fit.
**Method.** Post hoc only: no rescoring of T3b, no band or config edits, no new simulation runs
beyond the existing T3a/T3b outputs (`runs/t3a`, `runs/t3b/*`) and the T2/H1 M1c outputs.
1. Three-way decomposition (row selection, truth definition, curvature model) for A, B, C, main
   and start windows, with bootstrap intervals over faces and the spread over placements.
2. Truth definition: read-back (rate-window velocity at interval ends) against interval truth
   (interval displacement over dt) on the same faces; the end-0 against end-1 slope gap and the
   effect of the rate-window length; the same on T2 and H1 so the three are comparable.
3. Curvature model shortfall split by face size, R/h, curvature sign, and wall adjacency
   (T3a only), compared with T2 and H1.
4. A recommendation: which truth is the absolute reference for P0 (matched-row interval truth as
   in M1c and H1, or read-back), and a stated common-scale bias bar with its spread over
   realizations (T2, H1, A, B, C).
**Judging rule (diagnostic).** (x1) the decomposition terms sum to the observed gap within 2
points per class; (x2) the truth-definition term is explained (rate window, interval timing) or
reported as unexplained; (x3) the curvature-model term is localized to a face subset or reported
as uniform; (x4) the reference and bias bar are stated with the evidence. **Budget** 1.5 hours;
Opus implementer. **Stop rule.** If (x1) leaves more than 4 points unexplained in any class,
report the residual and stop rather than adding terms.

## E0: null pair on Anneal0 (odd against even layers)

Decided by the loop (Frankie delegated decisions for this thread on 2026-12-03), D-20261130-N158.
The first step that reads real voxels. **G-blind applies:** no velocity-curvature statistic, no
mobility fit, no class ratio on real data until P0 is signed. E0 measures the noise floor and
bias of the estimators on a pair with no motion: the odd and the even layers of
`data/anneal0_4um.npz`, two half-z-resolution views of one state (8 um z spacing, offset 4 um).
Its outputs set P0's noise model, outlier rule and which bias-bar tier P0 cites (X1, N156).
**Step 0, pre-registration of E0 itself.** Before any real-data number: commit the E0 config,
the grader, and the pass/fail criteria below with their thresholds, as in T3b.
**Step 1, validate the split on simulated states.** Apply the identical odd/even split to T3a A
states (vexp at 4 um), where truth curvature is known. Show how the half-difference statistics
map to the full-resolution errors of k^ (rim curvature as the frozen M1c uses it) and of the
displacement `y_piece`, with the z-spacing scaling from half to full measured, not assumed.
Report the map with intervals.
**Step 2, real data (geometry only).**
- Curvature null per face-size bin and estimated R/h bin: variance of the half difference of k^
  against the M1b/`nvar` noise model used for de-attenuation; k^ rms; sign agreement between
  halves. This sets the dilution share of the curvature term (X1 (x3)).
- Displacement null: noise floor and bias of `y_piece` between halves, with the known 4 um z
  offset modelled or removed (by interpolating or by the step-1 map); outlier and heavy-tail
  rate. This sets P0's outlier rule.
- Which tier the real data resembles: face-size distribution, estimated R/h distribution,
  background-responsibility fraction of the frozen fit's noise component (computed on k^ only,
  no velocity), wall adjacency, and the share of faces where the estimated curvature says the
  smaller grain grows (sign from geometry only), against T3b and T2/H1.
- Label-noise level near boundaries (conf), to feed the virtual-experiment corruption settings.
**Judging rule.** (e1) step 0 committed before any real-data read (git time against the run's
recorded start); (e2) step-1 map established with intervals; (e3) real-data noise ratios stated
against the simulation's, per bin, with the factor by which P0's bias bar must widen; (e4) the
outlier rule and the tier proposed for P0, with evidence. **Budget** 3 hours; Opus implementer.
**Stop rule.** If the step-1 map cannot be established (the split does not predict
full-resolution error on simulated states), report that before touching real data.

## E0b: null pair with a class-stratified map (E0 repeated)

Decided by the loop (Frankie delegated decisions for this thread on 2026-12-03), D-20261130-N164.
E0 (findings_e0.md) stopped at step 1: the y_piece map transferred from A to B (marginal at
>=256 h^2), the k^ map failed at >=256 h^2 (1.18 against 0.85-1.15), driven by A's large twin
faces, whose curvature error is common to both halves and invisible to any between-halves null.
B (permuted orientations) is not a same-composition hold-out for A. G-blind applies as in E0.
**Step 0 (committed before any E0b measurement, pilot or otherwise, on A2 or real data).**
Lesson from E0: nothing on the hold-out or real data runs before this commit, and the run
directory records its start time after it.
- A2: a new T3a realization with measured orientations and a pair-draw seed other than 52
  (seed 71), the same kernels, settling and schedule as A; run alone. The T3a memory fix
  (measure the s_m 1.5 records after freeing the s_m 2 ones) may go in first if a test shows it
  changes no output.
- A class-stratified curvature map M_k(class x size bin) built from A (E0's A outputs reused).
  The prediction mixes classes by face shares. Classes come from measured misorientation; face
  shares are geometry, not a mobility class ratio (G-blind). Classes with under 100 rows fall
  back to pooled. The y_piece map as in E0.
- The judge on A2 with A's maps, for k^ (pooled mixture and per class) and y_piece: every judged
  bin within 0.85-1.15 at the point estimate, and the 95% upper bound under 1.25.
- The twin common-mode error carried into P0 as a simulation-tier systematic, sized from the twin
  Q_full / Q_null in A and A2.
- The e4 outlier rule recalibrated against A's and A2's own null tail rates (E0's branch was
  unreachable).
- Real-data rows restricted to the truth-valid simulation area floor (>= 64 um^2).
- Stop rule unchanged: if either map fails on A2, stop before real data.
**Step 1.** A2 run, vexp, E0 measurement of A2, judge.
**Step 2 (only if step 1 passes).** Real data as in E0 step 2, one read covering both quantities:
noise ratios per bin, the widening factor for P0's bias bar, the outlier rule, the tier.
**Judging rule.** (e1) step 0 committed before any E0b measurement (git time against recorded
starts); (e2) both maps pass on A2; (e3) real-data noise ratios and the widening factor stated;
(e4) outlier rule and tier proposed. **Budget** 2 hours; Opus implementer. If step 1 fails, E0 is
closed and P0 pre-registers a wider bar without a real-data noise term (option c).
