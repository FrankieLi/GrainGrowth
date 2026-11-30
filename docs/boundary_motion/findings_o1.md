# O1: cubic symmetry fix in ggm.orient

Side task from D-20261130-N22; judging rule in PLAN.md, section O1. Decisions D-20261130-N35, N36.

## Bug and fix

Confirmed. `_mat_to_quat` took each quaternion component's magnitude from the diagonal and its
sign from `copysign` of an off-diagonal difference. For a 180-degree rotation those differences
are zero, so the sign is lost. Three of the 24 cubic quaternions came out as duplicates of other
group elements, and the 180-degree rotations about [0,1,-1], [1,-1,0] and [1,0,-1] were missing.
The old set is a subset of the group (with repeats), so the old `misorientation_deg` is never
smaller than the true value: it can only overstate an angle, so it can only split grains, never
merge them. Over 100 000 random pairs, 12.5% (3 of 24) were overstated, by up to 87 degrees; the
old maximum was 86.8 degrees against the cubic limit of 62.8.

Fix: `_mat_to_quat` now uses Shepperd's method (largest diagonal combination first, other
components from off-diagonal sums and differences). Public API unchanged. `tests/test_orient.py`
checks 24 distinct unit quaternions equal to scipy's from the same matrices, closure under
product and inverse, the 62.8-degree bound and agreement with
`ggm.motion.properties.disorientation` on 10 000 random pairs (1e-6 deg), and zero
misorientation between g and S g for every true cubic rotation S. All four failed before the
fix; the full suite passes (29 tests).

## Effect on Anneal0

None. The old code reproduces `data/anneal0_4um.npz` bit for bit (labels, quat, conf, spacing,
origin), and so does the fixed code. At edge level, of the 9 854 945 face-neighbour voxel pairs
that the segmentation tests, not one gets a different angle (|difference| > 1e-6 deg), so no
threshold decision can change. The triangle-level segmentation (`ggm.segment_tri`, MR5 check V1)
also reproduces `data/anneal0_4um_trilevel.npz` exactly with both versions.

| Comparison with the volume in data/ | Grains (ref / new) | Mutual matches | Same grain | Changed voxels | Changed band voxels | Split | Merged |
|---|---|---|---|---|---|---|---|
| Voxel level, old code | 2430 / 2430 | 2430 | 100% | 0 | 0 of 1 573 134 | 0 | 0 |
| Voxel level, fixed code | 2430 / 2430 | 2430 | 100% | 0 | 0 of 1 573 134 | 0 | 0 |
| Triangle level, old code | 2416 / 2416 | 2416 | 100% | 0 | 0 of 1 573 112 | 0 | 0 |
| Triangle level, fixed code | 2416 / 2416 | 2416 | 100% | 0 | 0 of 1 573 112 | 0 | 0 |

Band: voxels within 4 um of a boundary (`ggm.fidelity.boundary_band`). Split or merged: a grain
with at least 8 voxels in more than one grain of the other volume.

Why it did not matter: the Anneal0 orientations are already reduced to the cubic fundamental
zone (all but 4 of 3 348 315 data voxels have the identity as their nearest-to-identity
operator). For pairs of fundamental-zone orientations the minimising operator is never one of
the 180-degree <110> rotations; at the 286 498 x-direction grain-boundary pairs the winners are
the identity (170 380) and 90- and 120-degree operators only.

Because the labels are identical, the MR4 and MR6 gate results are unchanged by construction and
were not rerun. Data from other sources that are not reduced to the fundamental zone would have
been affected; the fix matters for them and for any use of the full angle range.

`ggm.motion.properties.cubic_group` still builds its own group with scipy (N36).

## Reproduce

From the worktree root, with `data` linked to the main checkout (about 40 s in all):

```
git show bd13603:python/ggm/orient.py > runs/o1/orient_old.py
uv run python scripts/boundary_motion/o1/revoxelize.py /Users/sfli/Research/CMU/Ni/Anneal0.mic \
    runs/o1/orient_old.py runs/o1
uv run python scripts/boundary_motion/o1/compare.py runs/o1/orient_old.py runs/o1
uv run --group dev pytest -q tests
```

`revoxelize.py` rasterizes once and segments with each version (settings of
`scripts/voxelize_mic.py`); `compare.py` runs the triangle-level segmentation with each version
and writes `runs/o1/compare.json`. Outputs stay under `runs/o1/` (not committed).

## Shmem facts

- GrainGrowth boundary motion O1: ggm.orient cubic group fixed (Shepperd matrix-to-quaternion);
  the old set missed three 180-degree <110> rotations and only ever overstated angles.
- GrainGrowth boundary motion O1: the bug changed nothing on Anneal0; voxel and triangle-level
  labels are bit-identical because the mic orientations lie in the cubic fundamental zone.
- GrainGrowth boundary motion O1: MR4 and MR6 gates not rerun since labels are identical;
  ggm.motion keeps its own scipy cubic group.
