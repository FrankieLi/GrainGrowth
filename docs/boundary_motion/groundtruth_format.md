# Groundtruth, property model and measured-volume formats (I0)

Code: `python/ggm/motion/` (`groundtruth.py`, `properties.py`, `vexp.py`, `evaluate.py`).
Tests: `tests/motion/`. Decisions: D-20261130-N21 to N25.

## Conventions

| item | convention |
|---|---|
| length | mm in every file (the repository's unit); the evaluator reports um |
| axes | coordinates and array axes ordered (z, y, x), as in `data/anneal0_4um.npz` |
| time | the header's `time_unit` (for example `min` or `interval`) |
| face | grain pair (i, j) with i < j; label 0 is "no data", never a grain |
| normal | points from grain i into grain j |
| velocity, displacement | positive along the normal, that is when grain i grows into j |
| curvature kappa | k1 + k2 (sum of principal curvatures), positive when the centre of curvature is on j's side; curvature flow is v = M gamma kappa, and a sphere of grain i has kappa = -2/R |
| mesh orientation | `np.cross(v1 - v0, v2 - v0)` on the stored (z, y, x) coordinates points along the face normal |
| orientations | passive quaternions (w, x, y, z), as in `ggm.orient` |

## Groundtruth state: `<name>.json` + `<name>.npz`

One pair of files per simulated state. The JSON header:

| key | meaning |
|---|---|
| `format`, `version` | `"ggm-groundtruth"`, 1 |
| `state_id`, `time`, `time_unit` | identity and time of the state |
| `length_unit`, `axes` | `"mm"`, `"zyx"` |
| `prev_state`, `dt` | the state the displacements are measured from and the time since it (both null for a first state) |
| `analytic` | closed-form description when the state has one, else null (types below) |
| `domain` | `{"lo": [z,y,x], "hi": [z,y,x]}` in mm, the simulated box |
| `property_model` | the property-model JSON that assigned M and gamma (below), or null |
| `events` | list of `{"type": "face_vanish" or "grain_vanish" or ..., "time": t, ...}` since `prev_state` |
| `notes`, `arrays`, `counts` | free text, the `.npz` file name, array sizes for a quick look |

The `.npz` holds the arrays below, keyed `<group>/<name>`. Every group is always present;
an unused one has zero rows, so readers never test for keys.

| group / array | shape | meaning |
|---|---|---|
| `faces/pair` | (Nf, 2) int | grain ids, i < j |
| `faces/area` | (Nf,) | mm^2 |
| `faces/velocity` | (Nf,) | area-weighted mean normal velocity, mm per time unit |
| `faces/curvature` | (Nf,) | area-weighted mean kappa, 1/mm |
| `faces/displacement` | (Nf,) | mean normal displacement since `prev_state`, mm (NaN for a first state). The evaluator scores against this |
| `faces/M`, `faces/gamma` | (Nf,) | assigned mobility and energy (NaN when velocities are prescribed) |
| `faces/cls` | (Nf,) int | index into the property model's `classes`, `len(classes)` = background (as `PropertyModel.classify` returns); -1 when no class was assigned (prescribed velocities) |
| `faces/plane` | (Nf, 3) | mean unit normal (i to j) in the sample frame, NaN where undefined |
| `mesh/vertices`, `mesh/triangles` | (V, 3), (T, 3) | fine boundary mesh (patches), 10 to 20 times finer than h |
| `mesh/tri_face` | (T,) int | row of `faces` each triangle belongs to |
| `mesh/tri_velocity`, `mesh/tri_curvature`, `mesh/tri_displacement` | (T,) | per-patch groundtruth |
| `junctions/tl_grains` | (Nt, 3) int | the three grains of each triple line |
| `junctions/tl_offsets`, `junctions/tl_points` | (Nt+1,), (P, 3) | triple lines as polylines: line k is `tl_points[tl_offsets[k]:tl_offsets[k+1]]` |
| `junctions/tl_velocity` | (P, 3) | velocity vector at each polyline point |
| `junctions/qp_grains`, `junctions/qp_position`, `junctions/qp_velocity` | (Nq, 4), (Nq, 3), (Nq, 3) | quadruple points |
| `grains/grain_id`, `grains/volume`, `grains/volume_rate`, `grains/quat` | (G,), (G,), (G,), (G, 4) | per-grain groundtruth; the quaternion pair of a face is `quat[i]`, `quat[j]` |
| `fine/labels`, `fine/spacing`, `fine/origin` | (nz, ny, nx), (3,), (3,) | fine label grid, origin = centre of voxel (0, 0, 0) |

The virtual experiment needs a label field: it uses `analytic` when present, else
`fine/labels`. A state that has only a mesh cannot be voxelized yet, so the T1 front tracker
must also write fine labels (or add an inside test).

Analytic types (lengths in mm):

- `{"type": "sphere", "center": [z,y,x], "radius": r, "inside": i, "outside": j}`
- `{"type": "plane", "point": [z,y,x], "normal": [nz,ny,nx], "below": i, "above": j}`

T0 adds the other closed forms (cylinder, saddle, torus) to `ggm.motion.analytic`.

## Property model: JSON

```json
{"format": "ggm-property-model", "version": 1, "name": "example-ni-3class",
 "units": {"M_gamma": "mm^2/min", "gamma": "J/m^2"},
 "classes": [
   {"name": "twin", "criterion": {"type": "axis_angle", "axis": [1,1,1], "angle_deg": 60, "tol_deg": 8.66},
    "M_gamma": {"mean": 1.4e-7, "scatter": 0.2, "dist": "lognormal"}, "gamma": {"mean": 0.06, "scatter": 0.1}},
   {"name": "low_angle", "criterion": {"type": "angle_below", "angle_deg": 15}, "...": "..."}],
 "background": {"name": "general", "M_gamma": {"mean": 1.4e-6, "scatter": 0.3}, "gamma": {"mean": 0.9, "scatter": 0.1}}}
```

Classes are tried in order and the first match wins; unmatched faces take the background.
`scatter` is the coefficient of variation; `dist` is `lognormal` (default) or `normal`
(clipped at 0); M = M_gamma / gamma. Criteria: `axis_angle` (deviation from a reference
misorientation under cubic symmetry on both sides, Brandon-style tolerance), `angle_below`,
`angle_above`, `all`. Example: `scripts/boundary_motion/i0/property_model_example.json`.
`PropertyModel.assign(q1, q2, rng)` returns class, M_gamma, gamma and M per face.

## Measured volume (virtual experiment output): `.npz`

Same layout as `data/anneal0_4um.npz`, readable by `ggm.voxelize.Volume.load`: `labels`
(nz, ny, nx) int32 with 0 = no data, `spacing` (3,), `origin` (3,), `conf` (0 where a voxel
was dropped), optional `quat` (from the grain orientations), and `meta_json`, the
virtual-experiment settings (spacing, sampling rule, corruptions, seed, layer shifts).

Order of operations: rigid motion of the sample, per-layer in-plane shifts, sampling on the
grid (`centre` point, or `majority` over k^3 sub-points), label noise on boundary voxels
(a voxel takes a different neighbour's label with probability p), missing voxels (a fraction
of boundary voxels, or of all voxels, set to 0 with conf 0). One seeded generator drives all.

## Estimator output and evaluator results

An estimator returns `ggm.motion.evaluate.EstimatorOutput`: per-face pair and displacement
(mm over the interval; a pair given as (j, i) has its sign flipped), optional per-face
curvature, per-patch points and values, reconstructed surface points, triple lines and
quadruple points, class mobilities, wall time and peak memory.

`evaluate(runs)` takes one (truth state, output) pair per simulation seed and returns one
dict, written as one JSON line, plus per-face CSV rows. Errors are weighted by the truth
area (face area, or triangle area for patches) and carry 95% bootstrap intervals that
resample runs, then faces within each run. Reported: face displacement RMS, bias, relative
RMS and bias, in um and in voxels; face curvature RMS and bias in 1/um and relative; the
same for patches; surface distance mean and p95 (exact for analytic truth, else distance to
the fine mesh); triple-line and quadruple-point position and velocity errors; noise floor
(mean |d| on faces whose true displacement is zero); counts of matched, missing and extra
faces; cost; and mobility recovery per class against the generating property model.
