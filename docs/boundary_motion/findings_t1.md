# T1 findings: prescribed-velocity front tracker

Branch `feature/boundary-motion-t1`. Gate: passes, all five geometries, stop rule not used.

![five geometries and their exact solutions](results/t1_geometries.png)

Top row: mid-z slice of the fine labels at the last state, over the boundaries of the first
state in black. Bottom row: tracker (circles) against the exact solution of each geometry
(lines), as change since t = 0.

Reproduce (about 55 s on the Mac for the script, 41 tests in 12 s):

```bash
uv run --group dev python -W ignore scripts/boundary_motion/t1/run_t1.py --out runs/t1
uv run --group dev pytest -q tests
```

## Result

Box 256 um, 6 states one interval apart, groundtruth with fine labels at 0.8 um. Numbers
from `results/t1_geometries.csv`; the series behind the plot is `results/t1_exact.csv`;
the gate clauses are in `results/t1_gate.json`.

| geometry | law | grains / faces / triple lines / quad points | triangles (edge um) | face displacement per interval, rms and max (um) | labels vs mesh volume, max rel | tracker vs exact, max rel | fine labels vs exact labels |
|---|---|---|---|---|---|---|---|
| sphere | M gamma kappa | 2 / 1 / 0 / 0 | 5120 (6.0) | 4.70, 5.39 | 1.6e-4 | 1.3e-5 (radius) | |
| cylinder | M gamma kappa + c | 2 / 1 / 0 / 0 | 21420 (3.4) | 4.39, 4.65 | 7.4e-4 | 2.0e-10 (radius) | |
| tricrystal | M gamma kappa | 3 / 3 / 1 / 0 | 8364 (5.7) | 3.11, 3.81 | 2.0e-4 | 2.9e-5 (triple line, wall contact) | |
| four grains | spatially varying | 4 / 6 / 4 / 1 | 20243 (4.0) | 0.85, 1.72 | 5.2e-5 | 2.0e-8 (quadruple point) | 1.0e-5 mismatch |
| Voronoi cluster | constant per face | 9 / 25 / 28 / 11 | 30797 (4.1) | 1.68, 4.00 | 4.9e-5 | 3.1e-15 (grain volumes) | 0 mismatch |

Gate, clause by clause:

| clause | result |
|---|---|
| each geometry runs (setup, 5 intervals, groundtruth writing) in under a minute | 3, 10, 12, 6 and 12 s |
| every state passes `GroundTruthState.validate` and reloads | 30 of 30 |
| fine-label grain volumes within 1% of mesh volumes | worst 0.074% (cylinder) |
| sphere matches R^2 = R0^2 - 4 M gamma t within 1% in radius | worst 0.0013% |
| states voxelize at h = 4 um and pass through D1 and the evaluator | 180 of 180 face intervals matched |

- **Junctions follow the exact solutions.** The tricrystal's triple line and its wall
  contacts both climb at the grim-reaper speed (4 um per interval) to 0.004 um over 20 um,
  with the arm normals 59.0 degrees apart on the first row of triangles (60 at the line
  for 120 degree dihedral angles; the arm turns about 1 degree per row). The quadruple
  point of the four-grain case follows the flow map of its velocity field to 3e-6 um over
  27 um of travel. The Voronoi cluster reproduces the grain volumes of the
  moving power diagram to round-off, and its fine labels equal the exact labels at all of
  100 000 sampled voxels.
- **No topology change, by construction.** The connectivity is fixed; all 28 triple lines
  and 11 quadruple points of the cluster keep their grains for the whole run.
- **Triangle quality drops where faces grow or shrink at junctions.** Worst triangle
  quality (1 = equilateral) goes from 0.59 to 0.32 in the cluster and from 0.58 to 0.24 in
  the four-grain case over the 5 intervals; the curvature-flow cases stay above 0.82.
  Tangential relaxation spreads the stretch but cannot add or remove triangles.
- **First D1 numbers on a network** (h = 4 um, centre sampling, face displacement RMS over
  5 intervals): naive area 1.51 (sphere), 1.07 (cylinder), 0.57 (tricrystal), 0.32
  (four grains), 0.53 um (cluster); with the Crofton factor 0.12, 0.73, 0.72, 0.15, 0.18 um.
  The Crofton factor helps where normals are spread and hurts on the cylinder and the
  tricrystal, whose normals are confined to a plane, as the I0 note on planar beds said.

## Built

| piece | where |
|---|---|
| network: vertices, triangles by face, triple-line and quadruple-point vertices, wall sliding, junction velocity by weighted least squares | `fronttrack/network.py` |
| laws: constant, spatially varying, M gamma kappa + c, advection by a field | `fronttrack/laws.py` |
| midpoint stepping, tangential relaxation, displacement and swept-volume bookkeeping | `fronttrack/evolve.py` |
| scanline voxelization of the mesh into fine labels | `fronttrack/labels.py` |
| five geometries, power-diagram mesher, exact references | `fronttrack/geometries.py` |
| groundtruth output: faces, patches, junction polylines and points with velocities, grains, fine labels | `fronttrack/output.py` |
| tests | `tests/motion/test_fronttrack.py`, `test_fronttrack_labels.py`, 16 |

No shared file was changed. Decisions D-20261130-N30 to N34.

## Left for T1v

- Convergence in mesh size and time step for each geometry; only one resolution was run.
- Junction angles measured along whole triple lines and at the quadruple point under
  curvature flow; here only the tricrystal's angle was checked, from first-row normals, and
  the four-grain and cluster cases ran with prescribed velocities only.
- MacPherson-Srolovitz on a curvature-driven cluster. The walls then pull every face to a
  right-angle contact, and faces will vanish sooner than under the mild prescribed speeds.
- Unequal M or gamma across the faces of one junction: coded (weights 1/M, forces gamma)
  but not tested.
- The four-grain case moves less than the others (face means 0.15 to 1.7 um per interval,
  D-N34). A geometry whose faces do not graze the walls would allow v dt / h near 1.
- Independent random face speeds (`voronoi(compatible=False)`) run and conserve volume, but
  have no exact reference.
