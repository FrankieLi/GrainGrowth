# Full-volume build with the production arm (D-N4)

All 70 layers of Anneal0 (70 x 307 x 336 voxels at 4 um, 2,430 grains), 2026-11-28.
Arm: `--facet-topology 2 --facet-distance 0.001 --facet-size 0.004 --edge-size 0.004
--perturb 60 --exude 60`. Numbers: `docs/autoresearch/results/full_prod.json`.

| quantity | value |
|---|---|
| grains kept (G1) | 2,430 of 2,430 |
| grain-adjacency Jaccard (G2) | 0.990 |
| grains split into pieces | 2 |
| tetrahedra / vertices | 5.59 M / about 1 M |
| share of tetrahedra with a dihedral angle under 5 deg (G3) | 0.30% |
| boundary distance, mesh to measured boundary, mean (um) | 1.29 |
| boundary distance, measured boundary to mesh, 95th percentile (um) | 2.23 |
| boundary-band accuracy on the measured layers (fit check, not a test) | 99.997% |
| staircase index | 0.109 |
| time / peak memory (G4) | 174 s / 2.8 GB |

All gates pass. The mesh sits on average 1.3 um (a third of a voxel) from the measured
boundaries, and 95% of the measured boundary is within 2.2 um of it. CGAL printed "features
protection has reached maximal number of loops" during protection but finished; the mesh
passes every check, so this is noted, not acted on.

Outputs (not committed, in `runs/full/prod/`): `mesh.binary.cgal` (CGAL binary c3t3),
`mesh.xmesh`, `mesh.patches.tsv` (grain pair per boundary patch), `mesh.features.polylines.txt`
(junction lines), `mesh.stats.json`.

## Addendum: the MR4 gap prediction as 4 um to 2 um upsampling (D-N5 test)

Same production arm on the full volume with one predicted layer in each 4 um gap
(`python/ggm/zpredict.py`, 139 layers at 2 um). Numbers: `results/full_prod_zp.json`.

| quantity | plain (above) | with gap prediction |
|---|---|---|
| grains kept (G1) | 2,430 | **2,428 (fails)** |
| adjacency Jaccard | 0.990 | 0.975 |
| grains split | 2 | 41 |
| boundary distance mean / p95 (um) | 1.29 / 2.23 | 1.37 / 2.25 |
| fit on measured layers | 99.997% | 99.92% |
| tetrahedra, time, memory | 5.59 M, 174 s, 2.8 GB | 6.68 M, 198 s, 3.5 GB |

The gap prediction helps when the gaps are 8 um (held-out builds) but hurts on the full
4 um build: it loses two grains and many contacts. Full builds keep the plain production arm.
The held-out gain says the method predicts boundaries between layers better than CGAL's own
interpolation; at 4 um spacing the extra predicted layer mostly thins small features.
