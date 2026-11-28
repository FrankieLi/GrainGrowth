# MR1: the label field (H1, H2) and the base arm, on test beds A and B

Held-out builds (every other layer seen), 2026-11-28. Numbers:
`docs/autoresearch/results/mr1_*.csv`. BBA is the held-out boundary-band accuracy: the share of
points within 4 um of a grain boundary, on layers the mesher never saw, that the mesh puts in
the right grain. "Base" is the default plus `--facet-topology 2 --facet-distance 0.001`
(decision N1).

Reading the table: one row per arm. The copy-layer baseline (copy the seen layer below) is
82.71% on A and 82.80% on B.

| bed | arm | BBA | boundary dist. mean / p95 (um) | split | staircase | cells | s |
|---|---|---|---|---|---|---|---|
| A | default | 92.03% | 1.88 / 4.71 | 54 | 0.087 | 1.44 M | 28 |
| A | no junction lines | 88.03% | 2.84 / 7.68 | 184 | 0.040 | 0.37 M | 2 |
| A | centroid seeds (old XDM) | 92.04% | 1.90 / 4.83 | 43 | 0.087 | 1.41 M | 28 |
| A | **base** | **92.21%** | **1.70 / 3.55** | **2** | 0.106 | 1.65 M | 29 |
| A | base + weights sigma 8 um | 90.89% | 1.82 / 4.06 | 3 | 0.066 | | |
| A | base + weights sigma 6 um (on default) | 91.00% | 1.96 / 4.87 | 58 | 0.061 | 1.44 M | 28 |
| A | base + weights sigma 2 or 4 um | did not finish in 20 min (junction protection loops) | | | | | |
| A | base + shape-based z interpolation x2 | 90.37% | 1.78 / 3.76 | 5 | 0.099 | | |
| B | default | 92.18% | 1.87 / 4.69 | 57 | 0.092 | 1.36 M | 22 |
| B | **base** | **92.39%** | **1.69 / 3.53** | **4** | 0.112 | 1.57 M | 24 |

All arms keep every grain seen (gate G1) except the centroid seeds (one grain lost on A).
Adjacency Jaccard is 0.948 on A for all arms except no junction lines (0.913) and z
interpolation (0.907, fails gate G2). Sliver share is about 1.6% for all (gate G3 passes).
The base arm repeated gives identical numbers (runs are seeded).

What it says:

- The base arm is confirmed on B: +0.21 BBA points, split grains from 57 to 4, boundary
  distance p95 from 4.7 to 3.5 um, for 15% more cells. It becomes the reference arm.
- **H1 is refuted for now.** Gaussian label weights lower the staircase index by a third but
  cost 1.2 to 1.3 BBA points at sigma 6 to 8 um. At sigma 2 and 4 um the junction
  protection does not terminate with weights on (a CGAL issue to work around in MR2).
- **H2 is refuted.** Shape-based interpolation along z, by itself and before any mesh, gets
  90.3% of A's boundary-band voxels right; through the mesher it scores 90.37% and loses
  contacts (Jaccard 0.907). CGAL's labelled trilinear interpolation plus junction protection
  already predicts the missing layers better than per-grain signed-distance interpolation.
- Every change that lowers the staircase index has so far lowered BBA. The staircase index is
  therefore not a goal in itself on this metric; it stays a secondary number.

Decision D-20261128-N2 (yours to overrule): the base arm is the MR2 reference. MR1's
"combined" arm is dropped (both label-field ideas lost). MR2 (junction lines) goes next,
including a way to make weights and junction protection work together (a larger
`--edge-min` with weights).
