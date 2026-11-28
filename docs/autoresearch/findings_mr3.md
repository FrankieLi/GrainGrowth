# MR3: surface criteria and optimizers (H4, H5)

Held-out build, bed A, 2026-11-28. Numbers: `docs/autoresearch/results/mr3_bedA.csv`. BBA is
the held-out boundary-band accuracy. All arms use `--facet-topology 2`. Note: in held-out
builds the mesher's size defaults scale with the largest voxel side, 8 um (z), so the default
facet size and edge size are 16 um; the base arm has facet size 16 um.

Reading the table: one row per arm. All arms keep every grain (G1) and every contact the base
keeps (Jaccard 0.948, G2). "Slivers" = share of tetrahedra with a dihedral angle under 5 deg.

| arm | BBA | boundary dist. mean / p95 (um) | split | staircase | slivers | cells | s |
|---|---|---|---|---|---|---|---|
| base (distance 1 um, size 16 um) | 92.21% | 1.70 / 3.55 | 2 | 0.106 | 1.6% | 1.65 M | 35 |
| distance 0.5 um, size 4 um | 92.27% | **1.56 / 2.86** | 2 | 0.131 | 1.5% | 2.57 M | 52 |
| distance 0.5 um, size 8 um | 92.24% | 1.57 / 3.04 | 2 | 0.130 | 1.6% | 2.44 M | 48 |
| distance 1 um, size 4 um | 92.29% | 1.62 / 3.02 | 2 | 0.112 | 1.6% | 1.90 M | 42 |
| distance 1 um, size 8 um | 92.25% | 1.70 / 3.50 | 2 | 0.105 | 1.6% | 1.66 M | 37 |
| distance 2 um, size 4 um | 92.32% | 1.63 / 3.07 | 7 | 0.108 | 1.6% | 1.80 M | 41 |
| distance 2 um, size 8 um | 92.23% | 1.80 / 4.04 | 8 | 0.093 | 1.6% | 1.48 M | 31 |
| base + ODT 60 s | 92.06% | 1.69 / 3.40 | 24 | 0.113 | 1.3% | 1.64 M | 92 |
| base + Lloyd 60 s | 92.32% | 1.67 / 3.36 | 13 | 0.104 | 1.7% | 1.65 M | 94 |
| base + perturb 60 s + exude 60 s | 92.21% | 1.70 / 3.55 | 2 | 0.106 | **0.37%** | 1.60 M | 93 |

What it says:

- **BBA is flat**: every arm is within 92.06 to 92.32%, a tie under the 0.2-point rule. Surface
  criteria and optimizers do not change how well the mesh predicts unseen layers. The
  held-out accuracy is set by the label field and the junction lines, not by surface
  resolution.
- Finer surfaces do lower the boundary distance (p95 3.55 to 2.86 um at 0.5 um distance and
  4 um size), at 1.6 times the cells. That matters for curvature and velocity, which read the
  surface position directly.
- Perturb + exude cut slivers from 1.6% to 0.37% and change nothing else. ODT and Lloyd split
  more grains (24 and 13) and are not used.
- A handful of tetrahedra (8 of 1.6 M) are exactly flat in every arm, all with vertices on one
  plane; to be removed before FEM (open item).

Decision D-20261128-N4 (yours to overrule): the production arm for full builds is
`--facet-topology 2 --facet-distance 0.001 --facet-size 0.004 --edge-size 0.004 --perturb 60
--exude 60`. The tuning knobs of the CGAL pipeline are used up on BBA (MR1 to MR3 all within
0.3 points of each other); further gains need a different pipeline (MR4, surface first) or a
better reference (MR5, V1).
