# MR0: baselines of the ported mesher (pilot crop)

Test bed: the pilot crop (z 14:56, y 80:230, x 90:240; 738 grains in the seen layers), held-out
build (every other layer seen, 8 um apart), 2026-11-22. Code at the commit that adds this page.
Numbers: `docs/autoresearch/results/mr0.csv`.

Reading the table: one row per arm. BBA (boundary-band accuracy) is the share of points within
4 um of a grain boundary, on the layers the mesher never saw, that the mesh puts in the right
grain. It is the held-out boundary-band accuracy (higher is
better); the copy-layer baseline on this crop is 82.6%. "Split" counts grains whose mesh falls
into more pieces than the reference. "Slivers" is the share of tetrahedra with a dihedral angle
under 5 deg.

| arm | BBA (held-out boundary-band accuracy) | boundary dist. mean / p95 (um) | grains lost | split | staircase | slivers | cells | s |
|---|---|---|---|---|---|---|---|---|
| default (junction lines, image seeds) | 92.14% | 1.87 / 4.68 | 0 | 62 | 0.086 | 1.6% | 1.20 M | 23 |
| no junction lines | 88.15% | 2.86 / 7.73 | 0 | 153 | 0.038 | 0.8% | 0.30 M | 2 |
| Gaussian weights, sigma 6 um | 91.18% | 1.95 / 4.85 | 0 | 74 | 0.060 | 1.5% | 1.21 M | 23 |
| centroid seeds (old XDM) | 92.20% | 1.88 / 4.76 | **1** | 58 | 0.085 | 1.6% | 1.18 M | 22 |
| facet topology 2 (same patch) | 92.21% | 1.86 / 4.65 | 0 | 11 | 0.088 | 1.6% | 1.22 M | 22 |
| facet distance 1 um | 92.36% | 1.69 / 3.51 | 0 | 8 | 0.105 | 1.6% | 1.39 M | 21 |
| perturb + exude 30 s each | 92.14% | 1.87 / 4.68 | 0 | 62 | 0.086 | 0.4% | 1.16 M | 51 |

What it says:

- Every arm beats copying the layer below by about 9 points, so the mesher does predict
  boundaries between layers.
- Junction-line protection (the old XDM protecting balls, now CGAL feature detection) is
  worth 4.0 BBA points and halves the boundary distance. It stays on.
- Gaussian weights at 6 um cost 1.0 point while cutting the staircase index by 30%. So
  smoothing the labels without moving the boundary to the right place does not help; H1 is
  weaker than predicted, and MR1 should weight H2 (interpolation along z) more.
- The old centroid seeding loses one grain (gate G1 fails); CGAL's image seeds do not.
- `facet_topology 2` and a finer `facet_distance` cut split grains from 62 to 11 and 8 at
  almost no cost. Both are cheap and should become part of the base arm for MR1.
- Perturb and exude fix slivers (1.6% to 0.4%) and do not change BBA.
- All arms report a minimum dihedral angle of 0 deg: some tetrahedra are flat. Gate G3
  (share under 5 deg) passes for all, but flat elements must go before any FEM use
  (MR3).

Decision D-20261122-N1 (yours to overrule): the base arm for MR1 is default + facet
topology 2 + facet distance 1 um; MR0 is repeated on test bed A as the first part of MR1.
