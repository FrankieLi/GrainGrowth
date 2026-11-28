# MR2: junction lines (H3)

Held-out builds, beds A and B, 2026-11-28. Reference arm: base (`--facet-topology 2
--facet-distance 0.001`). Numbers: `docs/autoresearch/results/mr2_*.csv`. BBA is the held-out
boundary-band accuracy (share of points within 4 um of a boundary, on unseen layers, put in
the right grain).

Bed A has about 4,400 quad junctions and 9,400 triple-line segments between them (median
length 16 um), as detected by CGAL.

Reading the table: one row per arm; "did not finish" means junction protection stalled
("maximal number of loops") or crashed within the 20-minute limit.

| bed | arm | BBA | boundary dist. mean / p95 (um) | grains lost | split | cells | s |
|---|---|---|---|---|---|---|---|
| A | base (lines detected inside the mesher) | 92.21% | 1.70 / 3.55 | 0 | 2 | 1.65 M | 35 |
| A | same lines read from a file (path check) | 92.25% | 1.70 / 3.55 | 0 | 2 | 1.66 M | 34 |
| A | lines smoothed, sigma 2, 4 or 8 um | did not finish | | | | | |
| A | edge size 4 um (default 16 um = 2 x the 8 um z spacing) | 92.26% | 1.65 / 3.29 | 0 | 3 | 1.78 M | 46 |
| A | edge size 12 um | 92.21% | 1.70 / 3.55 | 0 | 2 | 1.65 M | 44 |
| A | weights sigma 4 um, edge-min 2 um | did not finish | | | | | |
| A | weights sigma 4 um, edge-min 4 um | 91.36% | 1.90 / 4.15 | **7** | 40 | 0.83 M | 17 |
| B | base | 92.39% | 1.69 / 3.53 | 0 | 4 | 1.57 M | 24 |
| B | edge size 4 um | 92.41% | 1.65 / 3.30 | 0 | 4 | 1.67 M | 27 |

What it says:

- **Smoothing the junction lines does not work in this pipeline.** A smoothed line no longer
  lies on the junction of the label field the mesher samples, and CGAL's protection then
  never settles. The old `BoundaryPointProcessor` idea needs a label field that moves with the
  lines, which is the surface-first pipeline (H6, MR4), not a change to the lines alone.
- Reading lines from a file reproduces the built-in detection, so `--features-file` is
  ready for MR4.
- A 4 um edge size (default 16 um in held-out builds) moves BBA by only +0.02 to +0.05 points (a tie under the ranking rule) but
  lowers the boundary distance p95 from 3.5 to 3.3 um on both beds, for 7 to 34% more time.
  It is worth using for the full-volume build, where boundary distance is what we read.
- Weights plus junction protection only terminate with a coarse edge-min (4 um), and then
  grains are lost (gate G1 fails). Weights stay off.

Decision D-20261128-N3 (yours to overrule): the reference arm stays base. Full-volume builds use
base + `--edge-size 0.004`. MR3 (criteria and optimizers) goes next; the junction-line
smoothing idea moves into MR4.
