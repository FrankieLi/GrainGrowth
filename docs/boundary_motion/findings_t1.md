# T1 findings: prescribed-velocity front tracker

Branch `feature/boundary-motion-t1`. Gate: passes, all five geometries, stop rule not used.

![five geometries and their exact solutions](results/t1_geometries.png)

Top row: mid-z slice of the fine labels at the last state, over the boundaries of the first
state in black. Bottom row: tracker (circles) against the exact solution of each geometry
(lines), as change since t = 0.

Reproduce (about 60 s on the Mac for the script; 92 tests on the track branch after T1v).
Numbers below are from the bed as regenerated in T1v (tracker relaxation changes, D-N40):

```bash
uv run --group dev python -W ignore scripts/boundary_motion/t1/run_t1.py --out runs/t1
uv run --group dev pytest -q tests
```

The script writes the slim results into `docs/boundary_motion/results` (committed); pass
`--results <folder>` to write them elsewhere. A rerun reproduces those files byte for byte.

## Result

Box 256 um, 6 states one interval apart, groundtruth with fine labels at 0.8 um. Numbers
from `results/t1_geometries.csv`; the series behind the plot is `results/t1_exact.csv`;
the gate clauses are in `results/t1_gate.json`.

| geometry | law | grains / faces / triple lines / quad points | triangles (edge um) | face displacement per interval, rms and max (um) | labels vs mesh volume, max rel | tracker vs exact, max rel | fine labels vs exact labels |
|---|---|---|---|---|---|---|---|
| sphere | M gamma kappa | 2 / 1 / 0 / 0 | 5120 (6.0) | 4.70, 5.39 | 1.6e-4 | 9.6e-6 (radius) | |
| cylinder | M gamma kappa + c | 2 / 1 / 0 / 0 | 21420 (3.4) | 4.39, 4.65 | 7.4e-4 | 2.0e-10 (radius) | |
| tricrystal | M gamma kappa | 3 / 3 / 1 / 0 | 8364 (5.7) | 3.11, 3.81 | 2.0e-4 | 2.9e-5 (triple line, wall contact) | |
| four grains | spatially varying | 4 / 6 / 4 / 1 | 20243 (4.0) | 0.85, 1.72 | 5.2e-5 | 2.0e-8 (quadruple point) | 1.0e-5 mismatch |
| Voronoi cluster | constant per face | 9 / 25 / 28 / 11 | 30797 (4.1) | 1.68, 4.00 | 4.9e-5 | 6.4e-15 (grain volumes) | 0 mismatch |
| Voronoi, independent speeds (extra, not gated) | constant per face | 9 / 25 / 28 / 11 | 7523 (8.2) | 2.39, 3.87 | 3.3e-3 | no exact solution | 3613 chain breaks |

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
  quality (1 = equilateral) goes from 0.59 to 0.32 in the cluster and from 0.58 to 0.238 in
  the four-grain case over the 5 intervals; the curvature-flow cases stay above 0.82.
  Tangential relaxation spreads the stretch but cannot add or remove triangles.
- **The cluster's 25 face speeds follow an 8-number law (D-20261130-N37).** The compatible
  construction draws one rate w'_i per grain and sets v_ij = (w'_i - w'_j) / (2 d_ij), d_ij
  the seed distance. The 25 speeds therefore come from 9 rates less one common offset, i.e.
  8 numbers: leaving any one face out, a least-squares per-grain fit of the other 24
  predicts its speed to round-off (6e-15 um per interval, worst of 25). An estimator could
  lean on that per-grain structure, which the plan's random per-face speeds were meant to
  rule out. It is forced, not chosen: faces that stay planar must move as a power diagram,
  and constant speeds that meet consistently at every triple line are exactly of this form.
  Per-face independence needs bent faces, i.e. `voronoi(compatible=False)` below.
- **Independent face speeds, as an extra geometry `voronoi_indep`.** At bed settings (4 um
  edges, 5 intervals of up to 4 um) the variant does not finish: interval 1 takes 50 steps
  (0.8 s), interval 2 640 steps (9 s), and interval 3 was still running after 4.5 minutes,
  with the smallest triangle altitude down from 0.9 to 0.012 um and worst quality 0.006.
  Cause: with incompatible constant speeds the least-squares junction velocity leaves a kink
  in each face next to its triple lines, and on the compressive side of a kink a constant
  normal speed converges the front onto itself (an eikonal shock). With fixed connectivity
  the first rows of triangles at the triple lines are crushed, and the step limit 0.1 a /
  max |u| shrinks with the altitude a (each step costs about 14 ms on 30797 triangles).
  A curvature viscosity on these faces (v = c + eps kappa, eps 10 to 40 um^2 per interval)
  only delays the collapse (10 and 20 um^2: interval 4, 40 um^2: interval 5 still running
  after 4.5 minutes), and was not kept. At 8 um edges (2 h; 8.2 um mean) the run takes 5.7 s and the extra gate rows
  pass: 6 of 6 states validate and reload, label vs mesh volume 0.33%, 125 of 125 face
  intervals matched through D1 and the evaluator (D1 naive RMS 0.87 um, Crofton 0.22 um).
  But the faces fold at the junctions from state 3 on: the scanline voxelizer reports 3, 698
  and 2995 chain breaks (consecutive crossings along an x ray whose grains disagree; 102 400
  rays) in states 3, 4 and 5, against 0 everywhere else, so only states 0 to 2 are clean.
  Face mean displacements differ from c t by up to 2.0 um after 5 intervals (median 4.5%,
  worst 21%), which is the bending the variant exists for. Topology handling or remeshing
  near junctions (T1v) is the real fix.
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

No shared file was changed. Decisions D-20261130-N30 to N34, and N37 from the review.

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
- Independent random face speeds (`voronoi(compatible=False)`) have no exact reference and,
  with fixed connectivity, fold at the triple lines: at 4 um edges they do not finish 5
  intervals in minutes, at 8 um they run in 6 s but only states 0 to 2 are clean (above).
  They need remeshing or topology handling near junctions before they can replace the
  compatible cluster.
