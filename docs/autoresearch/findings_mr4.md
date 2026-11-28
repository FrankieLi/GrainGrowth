# MR4: boundaries placed between layers (H6)

Held-out builds, beds A and B, 2026-11-28. Numbers: `docs/autoresearch/results/mr4_bedA.csv`,
`mr4_bedB.csv`. BBA is the held-out boundary-band accuracy. Copy-layer baseline: 82.71% (A).

Reading the table: one row per arm. "zp" arms first fill each gap between seen layers with a
predicted layer (`python/ggm/zpredict.py`), then run the unchanged mesher on the 4 um image.
All arms keep every seen grain (G1). Gates: Jaccard >= 0.938, slivers <= 2%, <= 10 min, <= 6 GB.

| bed | arm | BBA | Jaccard | slivers | boundary dist. mean / p95 (um) | split | staircase | cells | s | gates |
|---|---|---|---|---|---|---|---|---|---|---|
| A | base | 92.21% | 0.948 | 1.6% | 1.70 / 3.55 | 2 | 0.106 | 1.65 M | 42 | pass |
| A | **zp cubic** (cap 1, sigma 0.8, a 0.1) | **94.52%** | 0.952 | 1.5% | 1.64 / 3.60 | 10 | 0.093 | 1.58 M | 41 | pass |
| A | zp cubic, a 1/16 (Catmull-Rom) | 94.45% | 0.953 | 1.5% | 1.65 / 3.61 | 9 | 0.094 | 1.59 M | 41 | pass |
| A | zp cubic, sigma 1.0 | 94.35% | 0.951 | 1.4% | 1.65 / 3.62 | 17 | 0.094 | 1.58 M | 41 | pass |
| A | zp linear in z | 93.74% | 0.952 | 1.4% | 1.67 / 3.65 | 11 | 0.095 | 1.60 M | 42 | pass |
| A | zp cubic + production criteria (D-N4) | 94.53% | 0.952 | 0.29% | 1.52 / 3.04 | 10 | 0.099 | 1.84 M | 108 | pass |
| B | base | 92.39% | 0.957 | 1.6% | 1.69 / 3.53 | 4 | 0.112 | 1.57 M | 29 | pass |
| B | **zp cubic** (chosen on A, not tuned on B) | **94.65%** | 0.962 | 1.4% | 1.63 / 3.57 | 4 | 0.100 | 1.50 M | 28 | pass |

Times were taken with 6 meshers running; alone, zp cubic on A takes 30 s and 0.8 GB. The
prediction step adds 0.4 s. Smoke crop T0: base 91.39%, zp cubic 94.00%.

## The method

For each grain and each seen layer: the 2D signed distance to the grain outline, in voxels,
clipped to +-1 and blurred in the plane (Gaussian, sigma 0.8 voxel = 3.2 um). Along z the field
is interpolated with a four-layer cubic (midpoint weights -0.1, 0.6, 0.6, -0.1). Each new voxel
takes the grain with the smallest field. Seen layers are unchanged. The mesher then runs with
the base options and CGAL's own junction detection, so protection does not stall.

Why it works where H2 did not (voxel-domain BBA on A, before any mesh):

| predictor | BBA |
|---|---|
| H2: full signed distance, linear in z | 90.3% |
| clip +-3 voxels, no blur, linear | 90.9% |
| clip +-3, blur 1 voxel, linear | 93.1% |
| clip +-1, blur 0.8, linear | 93.8% |
| clip +-1, blur 0.8, cubic (chosen) | 94.5% |

The blur is worth about 2 points (outlines are noisy at the voxel scale), the clip about 0.7
(the unclipped distance lets a grain's size, not its outline, decide), the cubic about 0.7
(boundaries that move steadily are carried through the gap). The mesh keeps the voxel score.

## What it means

- H6 holds in this form: placing the boundary between layers explicitly gains 2.3 BBA points
  on A and 2.3 on B, more than ten times the 0.2-point target, with all gates passed and no
  extra cost. It is the first arm outside the 92.06 to 92.32% tie.
- This is a label-field route (option c of the brief), not a surface-net plus
  `Polyhedral_complex_mesh_domain_3` build. No C++ was changed. The surface is still CGAL's
  trilinear surface of a 4 um label image, so the staircase index only falls from 0.106 to 0.093.
- Split grains rise from 2 to 10 on A (4 and 4 on B). Boundary distance p95 is unchanged; the
  production criteria restore 3.0 um and 0.3% slivers on top of the new field.
- About 4.5 points remain to the 99% ceiling. Blur over 1 voxel loses accuracy fast (sigma 2:
  90.7% in voxels), so more smoothing is not the way; using confidence or orientation (H7) or a
  true smooth surface may be.
- Open: on a full build no layer is missing, so the method applies only as a 4 um to 2 um
  upsampling of z. Whether that improves the full-volume mesh cannot be scored with held-out
  layers and was not tested.

Needs a decision: adopt "zp cubic" as the reference arm for held-out builds, and whether to
try the 2 um z upsampling on the full build.

Reproduce: `uv run python scripts/autoresearch/mr4/make_zp_inputs.py runs/in/bedA_even
runs/in/bedA_even_zp`, then `scripts/autoresearch/sweep.py` with `scripts/autoresearch/mr4/arms.json`.
Voxel-domain sweeps: `scripts/autoresearch/mr4/vox_lab.py`, `vox_sweep.py`.
