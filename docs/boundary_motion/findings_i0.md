# I0 findings: infrastructure

Date 2026-11-30. Branch `feature/boundary-motion-i0`. Gate: passes as amended by
D-20261130-N21; the literal convergence clause fails for the naive estimator, for an
analytic reason the evaluator reproduces.

![sphere demo](results/i0_sphere.png)

Reproduce (2.3 s on the Mac, 25 tests in 1 s):

```bash
uv run --group dev python -W ignore scripts/boundary_motion/i0/sphere_demo.py --out runs/i0
uv run --group dev pytest -q tests
```

## Result

A sphere of radius 40 um shrinking to 36 um (true face displacement -4 um) was written in
the groundtruth format, read back, voxelized by the virtual experiment at h = 4 and 2 um
(centre sampling, 8 random sub-voxel centres per spacing), measured by D1 swept volume, and
scored by the evaluator. Numbers from `results/i0_sphere.csv`, 95% bootstrap intervals:

| estimator | h (um) | bias (um) | RMS (um) | RMS (voxels) | spread (um) |
|---|---|---|---|---|---|
| D1 naive area | 4 | +1.329 [1.311, 1.345] | 1.329 [1.311, 1.345] | 0.332 | 0.025 |
| D1 naive area | 2 | +1.339 [1.336, 1.343] | 1.339 [1.336, 1.343] | 0.670 | 0.005 |
| D1 Crofton area | 4 | -0.007 [-0.034, 0.018] | 0.037 [0.023, 0.054] | 0.009 | 0.037 |
| D1 Crofton area | 2 | +0.009 [0.004, 0.014] | 0.012 [0.007, 0.016] | 0.006 | 0.008 |

- **The naive estimator's error does not fall with h.** Counting voxel faces measures
  the integral of |n_z| + |n_y| + |n_x| over the surface, which is 3/2 of the area for any
  sphere at any spacing. D1 then returns 2/3 of the displacement, a bias of +4/3 um that only
  the scatter around it shrinks with h (0.025 to 0.005 um). The judging rule assumed the
  error would fall; it is bias-dominated, and the evaluator reports the analytic value within
  1%.
- **With the area divided by 3/2 (a stand-in for D2), the RMS error falls threefold** from
  4 to 2 um, with disjoint intervals. The remaining +0.009 um bias at 2 um is expected:
  swept volume over the mean of the two areas is 3.993 um, not 4, for a 40 to 36 um sphere.
- **Noise floor** on a zero-motion pair with 5% boundary label noise: 0.042 um at h = 4 and
  0.008 um at h = 2 (D1 Crofton).
- **Surface error** of the voxel-face surface: mean 0.66 um, p95 1.55 um at h = 4; half
  that at h = 2.

## Built

| piece | where |
|---|---|
| groundtruth format (faces, patches, junctions, grains, fine labels, events) | `groundtruth.py`, spec in `groundtruth_format.md` |
| analytic sphere and plane, icosphere | `analytic.py` |
| property model schema and sampler, cubic disorientation, Brandon test | `properties.py`, example JSON in `scripts/boundary_motion/i0/` |
| virtual experiment (cubic or anisotropic h, centre or majority, four corruptions) | `vexp.py` |
| evaluator (all plan metrics, hierarchical bootstrap, JSONL plus CSV) | `evaluate.py` |
| D1 reference estimator, naive and Crofton area | `estimators.py` |
| tests | `tests/motion/`, 25 |

Junctions fit the format cleanly (polylines with offsets), so the stop rule was not needed.

## Found on the way

`ggm.orient.cubic_symmetry_quats` returns wrong quaternions for 3 of the 24 cubic rotations
(the 180-degree rotations about [0,1,1]-type axes with mixed signs), so
`misorientation_deg` reports angles above the cubic maximum of 62.8 degrees (up to about
86 for random pairs). The motion package builds its own group (D-20261130-N22). The production
voxelizer uses `misorientation_deg` with a 0.5-degree threshold; whether this split any
Anneal0 grains is untested and is a separate follow-up, since fixing it changes the
reference volume.

## Next step needs

T0 (analytic bed) and T1 (front tracker) can start in parallel. T0 adds closed forms to
`analytic.py` and fills per-patch truth on fine meshes. T1 must write fine labels (or an
inside test) beside its mesh so the virtual experiment can voxelize it. D3 must use
(pi/8) kappa r^4 in the integral invariant, since kappa here is k1 + k2 (D-20261130-N23).
