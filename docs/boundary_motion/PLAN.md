# Boundary motion: plan

Owner: Frankie. Status: **proposed 2026-11-29; needs the owner's approval.** Nothing has been
run. The reasoning behind every step is in `ANALYSIS.md` (section numbers are given as A1 to
A12). The saved state is `STATE.md`; read it first after any restart. This plan follows the
form of `docs/autoresearch/PLAN.md` and uses the mesh that loop produces.

## The goal

Measure how grain boundaries move between the anneal states of the Ni sample, with methods
that are independent of the 2021 study (A8), and test four claims:

| id | claim under test | how it is tested |
|---|---|---|
| C1 | boundary velocity is proportional to curvature | signed face velocity against signed curvature, with noise in both modelled; share of faces moving toward their centre of curvature |
| C2 | velocity depends on boundary type | mode parameters of the fit; the 5 deg and 7 deg apertures of the 2021 study for comparison |
| C3 | motion is isotropic on average | the four tests of A4 |
| C4 | the network matters beyond a face's own type and curvature | the four tests of A10 |

## Depends on

- **The mesh loop** (`docs/autoresearch/`): the production arm (D-N4) for full builds. The
  analysis programs that read meshes are not ported yet (`docs/PORT_NOTES.md`, section 3):
  `BoundaryMotion`, `GrainGrowthAnalysis`, `GrainCurvatureEst.h`, `XDM_Monge.h`,
  `ExtractTripleLines`.
- **The reconstruction thread** (IceNine, raw images): states 1 to 5, and step BM8.
- **Inputs today:** only Anneal0 is voxelized (`data/anneal0_4um.npz`). Steps BM1 and BM2 can
  start on Anneal0 alone. Steps from BM3 need at least two states.

## Terms

- **State**: one measured microstructure (Anneal0 to Anneal5). **Interval**: two consecutive
  states.
- **Face**: the interface between one pair of grains. **Patch**: one boundary triangle.
- **Displacement** `d`: signed normal distance from a face in one state to the same face in
  the next, area-weighted over its patches (A2).
- **Swept volume**: volume that changes owner between two states; gross or net (A2).
- **Registration**: the rigid transform between two states; `psi` is the rotation about the
  cylinder axis, `h` the shift along it (A5).
- **Event**: a face or grain present in only one of two states.
- **Null pair**: two meshes of the *same* state built from disjoint layers (odd and even),
  as in the held-out builds of the mesh loop. Their true displacement is zero.
- **Synthetic bed**: a volume whose motion is known because it was simulated.

## Metrics the loop may optimize

All method choices are ranked on quantities whose true value is known. **No arm is ever ranked
by C1 to C4 or by any velocity-curvature statistic.** This is the main protection against
steering toward a preferred result.

**Primary: synthetic recovery error.** On the synthetic bed, the root-mean-square difference
between recovered and true face displacement, in um, area-weighted. Lower is better.

**Reported next to it, always:**

- **Noise floor**: mean absolute face displacement on the null pair, in um, overall and
  against normal direction. This is what an unsigned velocity would report for zero motion.
- **Registration recovery**: error in `psi` (deg), `h` and transverse shift (um) after a known
  rigid motion is imposed on the synthetic bed.
- **Bias**: mean signed face displacement on the null pair. It must be zero within its error.
- Share of faces matched, share flagged as events, seconds.

## Gates

Thresholds are proposals; the owner sets them.

| gate | rule |
|---|---|
| B1 registration | imposed rigid motion recovered within 1 um (a quarter voxel) and 0.05 deg on the synthetic bed |
| B2 no bias | null pair: mean signed displacement within two standard errors of zero, overall and per normal-direction bin |
| B3 matching | at least 95% of grains above the size cut are matched between states |
| B4 volume balance | inside the overlap, summed grain volume changes are zero within the voxel-count error |
| B5 cost | one interval, full volume, under 30 min and 8 GB |

## Steps

Budgets are left for the owner to set. Each step ends with a findings page in this folder
(`findings_bm<k>.md`), a rewritten `STATE.md`, and one shmem fact, as in the mesh RUNBOOK.

### BM0: inputs and inventory

List which states exist as `.mic`, voxelize and mesh each with the production arm. Answer the
open items below that are questions of fact: same scans as 2021 or not; layer spacing; is the
cylinder exterior inside the volume; sample diameter; any fiducial or end face.

### BM1: null pair and synthetic bed

1. **Null pair** on Anneal0: mesh odd layers and even layers separately. The held-out builds
   of the mesh loop already cover one parity (`scripts/make_inputs.py --keep-every 2`); the
   other needs an input made the same way from the remaining layers. Measure face
   displacement between the two meshes. Output: noise floor and bias (gate B2). With 8 um
   between layers this overstates the noise of a full build, so it is an upper bound.
2. **Synthetic bed**: start from the Anneal0 label volume, evolve it by a simple curvature
   flow (threshold dynamics) for a displacement of about 3 um, sample it on the measured
   layers, and impose a known rigid motion. The true displacement of every face is known.

Prediction: the noise floor is between 1 and 2 um, of the size of the 2021 signal (A8.2).

### BM2: registration

Arms, all scored by registration recovery on the synthetic bed:

| arm | description |
|---|---|
| R0 | the 2021 method: whole-voxel translation, least mean voxel disorientation |
| R1 | R0 with sub-voxel refinement |
| R2 | R1 plus rotation |
| R3 | cylinder exterior for four freedoms, label mismatch for `psi` and `h` |
| R4 | R3, then least squares on face displacements (2 x 2 solve, A5.3) |
| R5 | R4 with rotation fixed by lattice orientations |

Prediction: R0 leaves up to half a voxel; R4 and R5 pass gate B1.

### BM3: matching and events

Match grains by lattice orientation, centroid and volume; match faces by grain pair. Flag
events. Report the matched share (gate B3) and the size distribution of unmatched grains.

### BM4: displacement estimators

| arm | description |
|---|---|
| V0 | gross swept volume per face: Eq. 2 of the 2021 study |
| V1 | net swept volume per face |
| V2 | signed distance between meshes, area-weighted per face |
| V3 | V2 with a per-face error from the null pair, by normal direction |

Scored by synthetic recovery error. V0 is kept as the bridge to the 2021 numbers whatever its
score. Triple-line Frechet distance (A6) is computed as a check, not as an arm.

### BM5: curvature

Port the Monge-patch estimator (`XDM_Monge.h`, `GrainCurvatureEst.h`) to CGAL 6. Add a second
estimator that does not use the same surface fit (integral mean width per face, or curvature
of a smoothed signed-distance field). Score both on synthetic spheres and saddles voxelized at
the measured sampling. Report their face-by-face agreement on real data as the reliability of
curvature (A9).

### BM6: model and claims C1 to C3

Fit the face-level mixture (A3, A4) with a background mode and an outlier component. Run the
pre-registered tests. Report C1 with and without the correction for curvature and velocity
noise.

### BM7: claim C4, the network

The four tests of A10, in order. Tests 1 and 2 need only BM6 and the mesh. Test 4 needs the
synthetic bed pipeline of BM1 applied to a longer simulation.

### BM8: end to end from the raw images

Levels 2 and 3 of A11. Depends on the reconstruction thread. Its own plan is written when BM2
and BM4 have settled, since they define what the direct fit must beat.

### BM9: two pipelines, two datasets

Run the 2021 pipeline (R0, V0, DREAM.3D-style curvature, apertures) and this one on both this
data and the published archive, if it can be obtained. Four cells; differences along one axis
are method effects, along the other data effects.

## Fixed before any result on real data is seen

The owner signs these off in `STATE.md` before BM6 touches real intervals:

1. The unit (faces), the size cut for faces, and the event rule.
2. The outlier rule: the mixture's outlier component, not a hand cut. For comparison only, the
   2021 cuts (1 um/min, 0.6 per um).
3. The number of modes: chosen by BIC on the types alone, before velocities are attached.
4. The test statistic and the reference distribution for each of C1 to C4 (resampling whole
   grains).
5. Which registration and velocity arms are used, chosen in BM2 and BM4 on synthetic data.

## Independence, in one table

| stage | shared with the 2021 study? |
|---|---|
| raw data, reconstruction, grain matching | yes |
| segmentation, registration, type analysis | partly |
| mesh, signed-distance velocity, curvature (if two estimators), inference | no |
| analyst | yes; mitigated by the section above |

With the same scans this is a robustness reanalysis, not a strict replication (A9).

## Stop rule

Stop and report if a gate cannot be met by any arm; if the noise floor on the null pair is
above the expected signal with no way to lower it (then the face-level approach cannot answer
C1 and BM8 moves first); if a baseline does not reproduce on unchanged code and inputs; or if
the plan cannot be followed as written.

## Open owner items

| id | item |
|---|---|
| D-20261129-B0 | approve this plan: claims, metrics, gates, steps (proposed) |
| D-20261129-B1 | faces as the unit of analysis (proposed) |
| D-20261129-B2 | lattice orientations as the anchor for rotation (proposed) |
| Q1 | are the scans here the ones of the 2021 study? in-plane sampling differs in the two descriptions |
| Q2 | is the cylinder exterior inside the volume for every state? sample diameter? |
| Q3 | any fiducial mark or end face to fix the axial shift? |
| Q4 | reanalysis of the same scans only, or new scans as well? |
| Q5 | can the published data archive be used for BM9? |
| Q6 | where the analysis code lives (`python/ggm/motion/` proposed) |
