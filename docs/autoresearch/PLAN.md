# Mesh autoresearch: plan

Owner: Frankie. Mandate (2026-11-22): set up an autoresearch loop that iterates volumetric
and surface meshing algorithms so that the mesh represents Anneal0 more faithfully. The saved
state is `docs/autoresearch/STATE.md`; read it first after any restart. How a step is run:
`docs/autoresearch/RUNBOOK.md`. What the ported mesher does: `docs/PORT_NOTES.md`.

## The goal

The project measures grain growth from 3D orientation maps: grain boundaries come from the
maps, and we want to track how they move between anneal states and compare measured motion
with predicted motion. Boundary velocity and curvature are read off the mesh. So the mesh
must put each boundary where the measurement says it is, keep every grain and every
grain-to-grain contact, and not add shape that is not in the data (voxel staircases add
false curvature). Elements must be good enough for later finite-element or curvature work.

## Terms

- **Layer**: one measured .mic slice. Anneal0 has 70 layers, 4 um apart; in-plane the
  triangles are 5.6 um (generation 7 of a 0.72 mm triangle).
- **Reference volume**: the segmented label image from all 70 layers, 4 um voxels
  (`data/anneal0_4um.npz`; 0.5 deg grain threshold; 2,430 grains). See PORT_NOTES section 4.
- **Held-out build**: the mesher sees every other layer only (8 um apart). The layers it did
  not see are the **held-out layers**; they are the test.
- **Boundary band**: reference voxels within 4 um (one voxel) of a face between two grains.
- **Junction lines**: triple and quad lines, where three or more grains meet.
- **Arm**: one mesher setting or pipeline variant, run the same way on a test bed.

## The fidelity metric

Code: `python/ggm/fidelity.py`, run by `scripts/evaluate.py`. All numbers come from one
evaluation of one mesh.

**Primary: held-out boundary-band accuracy (BBA).** Take every voxel centre in the boundary
band on the held-out layers (one voxel in from the crop sides). Find the tetrahedron of the
mesh that contains it. BBA is the share of these points whose mesh grain equals the
reference grain. Higher is better.

Why this one. Interior points are right for any sensible mesh, so they are left out. Points
on the layers the mesher saw can be matched by copying the voxels, staircases and all, so a
mesh that reproduces the input perfectly is not thereby faithful. Between layers, the mesh
has to predict where the boundary is; a staircase is wrong there and a well-placed smooth
surface is right. So held-out BBA rewards a correct boundary shape, not a copy of the input.
Next to it we always report the **copy-layer baseline**: the BBA of guessing a held-out layer
by copying the seen layer below it (82.6% on the MR0 pilot crop). An arm that does not beat
it clearly has learned nothing between layers.

**Gates** (an arm that fails one is not a candidate, whatever its BBA):

| gate | rule |
|---|---|
| G1 grains kept | `grains_missing_seen` = 0: every grain present in the seen layers has tetrahedra |
| G2 contacts kept | `adjacency_jaccard` >= the default arm's value minus 0.01 |
| G3 element quality | `frac_dihedral_below_5` <= 0.02 (share of tetrahedra with a dihedral angle under 5 deg) |
| G4 cost | mesher time on test bed A <= 10 min, peak memory <= 6 GB |

**Secondary, reported side by side:**

- `acc_all`: accuracy on all in-sample held-out voxels.
- Boundary distance (um): two-sided, matched by grain pair: area-weighted mean from mesh
  boundary triangles to the reference boundary points, mean from reference points to the
  mesh, and 95th percentiles. On a full build (all layers) this measures how far the mesh
  strays from the measured boundary.
- `grains_split`: grains whose tetrahedra fall into more pieces than the reference voxels.
- Staircase index: area share of grain-boundary triangles whose normal is within 5 deg of a
  voxel axis. About 0.011 for a smooth surface with random orientation; higher means
  staircases. Lower is better, but only while BBA holds.
- `n_cells`, min dihedral angle, seconds.

Ranking: by held-out BBA on test bed A among arms that pass the gates; ties within 0.2
points go to the lower staircase index, then the lower cost. A winner is confirmed on test
bed B before it is called better. The full-volume build (all 70 layers) is run once per
winner, for the boundary distance and the gates, not for ranking.

## Test beds

| bed | voxels (z, y, x) | grains | use |
|---|---|---|---|
| T0 smoke | z 25:45, y 120:180, x 120:180 | 133 | does it run (seconds) |
| A | z 0:36, y 70:250, x 85:265 | 910 | tuning; held-out = odd layers 1..33 |
| B | z 36:70, y 70:250, x 85:265 | 864 | confirmation only, never tuned on; held-out = odd layers 37..67 |
| Full | all 70 layers | 2,430 | one build per winner, all layers |

A and B share 232 grains that cross z = 36, but no held-out layer. Inputs are made by
`scripts/make_inputs.py ... --keep-every 2` (held-out) or without it (full).
The MR0 pilot used an earlier crop (z 14:56, y 80:230, x 90:240; 738 grains).

## Hypotheses

Each arm is a change to the pipeline: voxels, then label field, then surfaces, then
tetrahedra. Ordered by expected gain per hour.

H1. **Sub-voxel label field.** CGAL places boundaries by labelled trilinear interpolation,
which is a staircase softened over one voxel. Gaussian label weights (CGAL 6, `--weights`,
sigma 2 to 8 um) or a smoothed indicator field resampled finer should place boundaries
between layers better. Risk: thin grains and sharp corners lost (G1, G2).

H2. **Interpolation along z.** The z spacing (8 um held-out, 4 um full) is the coarsest axis.
Shape-based interpolation (per grain, interpolate the signed distance between layers and take
the closest grain) builds a label image at 4 um or finer in z before meshing. This targets
the held-out metric directly and is the classic answer for anisotropic serial sections.

H3. **Junction lines.** Protecting junction lines kept BBA up by 4.8 points in MR0 pilot
(features on vs off). Next: smooth and resample the detected polylines before protection
(the old `BoundaryPointProcessor` idea; `--features-file`), and tune `edge_size`/`edge_min`.

H4. **Surface criteria.** `facet_distance`, `facet_size`, `facet_angle`, `facet_topology`:
accuracy against cost. Mostly a cost knob; expected small BBA change.

H5. **Optimizers.** ODT, Lloyd, perturb, exude: element quality (G3) and slivers. Expected
to change BBA little; needed for later FEM.

H6. **Surface first, then volume.** Extract a multi-material surface mesh directly (surface
nets or multi-label marching cubes on the smoothed field from H1/H2), smooth it with
junction lines held as constraints, then fill with tetrahedra
(`Polyhedral_complex_mesh_domain_3`). Gives direct control of boundary smoothness and
curvature. Larger build; one step to prototype.

H7. **Use the measurement, not only labels.** Each voxel has a fit confidence and an
orientation. Boundary voxels with low confidence carry less information on where the
boundary is. Confidence-weighted indicators (or misorientation-aware weights) in H1/H2
could move boundaries toward where the data are sure.

V1. **Check the grain definition.** Triangle-level segmentation (the old XDM++ order: join
triangles, then rasterize) against the voxel-level one used here: grain count, and the voxels
that change label. If they differ much near boundaries, the reference volume is revisited
before H1 to H7 are trusted (that change needs the owner).

## Steps

### MR0: baselines of the port (done on the pilot crop; repeat on A)

Arms: default (junction protection, CGAL interpolation, image seeds), no junction lines,
weights sigma 6 um, centroid seeds (the old XDM seeding), `facet_topology` 2, finer
`facet_distance` 1 um, perturb + exude 30 s each. Script `scripts/autoresearch/mr0/run.py`,
summary `runs/mr0/summary.csv`, findings `findings_mr0.md`. Budget: 15 minutes.

### MR1: H1 and H2, the label field

Arms: weights at sigma 2, 4, 6, 8 um; shape-based z interpolation to 4 um and to 2 um, with
and without weights; one arm combining the best of each. Prediction: z interpolation adds
2 to 4 BBA points on A over the default; weights alone add under 1 point and lower the
staircase index by a third. Budget: 1 hour of compute. Confirm the best on B.

### MR2: H3, junction lines

Arms: detected lines as they are; lines smoothed with a moving average over 2, 4 and 8 um
and resampled at `edge_size`; `edge_size` 1, 2, 3 voxels. Uses the MR1 winner's label field.
Budget: 1 hour.

### MR3: H4 and H5, criteria and optimizers

A small grid over `facet_distance` and `facet_size`, then ODT/Lloyd/perturb/exude on the best.
Reported as BBA against seconds and against `frac_dihedral_below_5`. Budget: 1 hour.

### MR4: H6, surface first

One prototype pipeline on T0, then A. Go on only if it reaches the MR3 winner's BBA within
0.5 points with a lower staircase index. Budget: 3 hours, a Fable 5.2 agent.

### MR5: H7 and V1

V1 first (no new meshing): triangle-level segmentation and the comparison. Then H7 as arms of
the MR1 type. Budget: 2 hours.

After each step: the full-volume build of the current winner, gates and boundary distance.

### MR6: learned gap prediction (after MR4)

MR4 fills each gap with a hand-set rule (clip 1 voxel, blur 0.8, cubic a 0.1) and scores
94.5% on A. MR6 learns the rule from data instead.

- **Training data without leakage.** The held-out layers of A and B are never read. Training
  uses the frame of the volume outside the A/B x-y crop (y 70:250, x 85:265), all 70 layers:
  odd layers there are targets, even layers are the inputs, exactly as in a held-out build.
  About 1.2 M sample voxels.
- **Model.** For each voxel of a gap, the candidates are the grains within 2 voxels in the
  seen layer below or above. Each candidate gets features: clipped, blurred signed distances
  at the four nearest seen layers for a few (clip, blur) settings, and (H7) the fit
  confidence near the voxel. A linear score per candidate, softmax over candidates, fitted
  by cross-entropy (numpy, no new packages); then a small nonlinear variant.
- **Arms** (voxel-domain BBA on A first, since the mesh keeps the voxel score):
  zp cubic (reference); learned linear, MR4 features only; + more (clip, blur) scales;
  + confidence; nonlinear. The best one is meshed with the base arm on A and confirmed on B.
- **Prediction:** +0.5 to 1.5 BBA points on A over zp cubic, gates unchanged.
- **Budget:** 2 hours. Script dir `scripts/autoresearch/mr6/`, findings `findings_mr6.md`.

## Stop rule

Stop and report if a step runs past twice its budget, if a baseline does not reproduce (the
default arm's BBA on A changes on unchanged code and inputs; runs are seeded, so it must be
identical), or if the plan cannot be followed as written.
