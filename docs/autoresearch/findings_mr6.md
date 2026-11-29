# MR6: learned gap prediction

Held-out builds, beds A and B, 2026-11-29. Numbers: `docs/autoresearch/results/mr6_bedA.csv`,
`mr6_bedB.csv`; fitted weights `mr6_models.json`. BBA is the held-out boundary-band accuracy.
Copy-layer baseline: 82.71% (A), 82.80% (B).

## Result

Mesh, base arm options (topology 2, facet distance 1 um) unless noted. All arms keep every
seen grain (G1). Gates: Jaccard >= 0.938, slivers <= 2%, <= 10 min, <= 6 GB.

| bed | arm | BBA | Jaccard | slivers | boundary dist. mean / p95 (um) | split | staircase | s | gates |
|---|---|---|---|---|---|---|---|---|---|
| A | zp cubic (MR4 reference) | 94.52% | 0.952 | 1.46% | 1.64 / 3.60 | 10 | 0.093 | 37 | pass |
| A | **zl quad** (learned) | **95.24%** | 0.953 | 1.45% | 1.62 / 3.52 | 6 | 0.093 | 36 | pass |
| A | zl quad + production criteria (D-N4) | 95.26% | 0.953 | 0.29% | 1.50 / 2.95 | 8 | 0.099 | 103 | pass |
| B | zp cubic | 94.65% | 0.962 | 1.44% | 1.63 / 3.57 | 4 | 0.100 | 35 | pass |
| B | **zl quad** (chosen on A, not tuned on B) | **95.39%** | 0.963 | 1.46% | 1.60 / 3.48 | 4 | 0.101 | 34 | pass |

The zp cubic rows reproduce MR4 (94.52%, 94.65%), so the baseline is unchanged.
The learned rule gains 0.72 points on A and 0.74 on B, with fewer split grains and a slightly
closer boundary; nothing else moves.

Voxel-domain BBA (before meshing; the mesh keeps it within 0.03 points), bed A:

| predictor | features per candidate | training rows | BBA |
|---|---|---|---|
| zp cubic (hand-set, MR4) | - | - | 94.53% |
| learned, MR4 features only | 2 | all ambiguous | 94.25% |
| learned, MR4 features only | 2 | interior | 94.40% |
| + confidence | 4 | interior | 94.63% |
| + three (clip, blur) scales | 9 | interior | 94.89% |
| + scales + confidence | 11 | interior | 95.05% |
| **quadratic in those 11** | 77 | interior | **95.26%** |
| quadratic, 5 or 6 scales | 170 / 230 | interior | 95.28% / 95.22% |

## The method

`scripts/autoresearch/mr6/zlearn.py`. For each voxel of a gap, the candidates are the 5 grains
with the smallest cubic clipped field (clip 3 voxels, blur 0.8); the true grain is among them for
99.99% of band voxels. Each candidate is described by its clipped, blurred 2D signed distance at
the four nearest seen layers, at three (clip, blur) settings in voxels: (1, 0.8), (3, 0.8),
(3, 2.0), reduced to z-flip-symmetric terms (sum of the two near layers, sum of the two far
layers, |difference of the near layers|), plus two confidence terms (fit confidence at the two
near layers times the candidate's field there). A quadratic score in these 11 numbers is fitted
by softmax cross-entropy (L-BFGS, L2 1e-3, 450,000 rows); the voxel takes the best candidate.

**No leakage.** Training uses only the frame of the volume outside the A/B x-y crop
(y 70:250, x 85:265), with even layers as inputs and odd layers as targets, as in a held-out
build. No voxel of a bed's held-out layers is read. Rows are limited to "interior" gaps
(no candidate outside the sample), because the frame is mostly the sample edge: trained on all
rows, the learned rule loses to MR4 on A (94.25%).

## What it means

- Learning the gap rule helps, but by 0.7 points, not the 1 to 5 hoped for. The gain comes from
  combining several boundary scales (+0.5) and a nonlinear score (+0.2); confidence (H7) adds
  0.15 to 0.4 once the training rows match the test rows.
- About 3.7 points remain to the 99% ceiling. Richer features of this kind have stopped
  helping (5 or 6 scales tie 3), so the next gain needs new information, not a bigger model:
  orientation (misorientation to each candidate), or a model that sees a patch rather than the
  candidate's field at one point.
- Training data are limited by the frame (0.44 M interior rows, mostly near the sample edge).

Decision D-20261129-N7: adopt "zl quad" as the reference for held-out builds. Full builds stay
plain (N6): this rule predicts 4 um gaps, and a full build has none.

Reproduce: `uv run python scripts/autoresearch/mr6/run.py --beds A,B --nfit 450000 --interior
--arms multic,quad --out runs/mr6/main`, then `scripts/autoresearch/mr6/make_inputs.py` and
`scripts/autoresearch/sweep.py` with `scripts/autoresearch/mr6/arms.json` (A), `arms_b.json` (B).
