# MR5 part V1: is the reference grain map the limit?

2026-11-28. Script: `scripts/autoresearch/mr5/v1_compare.py`; triangle-level labels saved to
`data/anneal0_4um_trilevel.npz` (not committed).

**Question.** MR1 to MR3 all land within 0.3 points of 92.2% held-out BBA. Is that limit set by
how the reference grains are defined? The old XDM++ code joins measured triangles first and
then rasterizes; `ggm.voxelize` rasterizes first and then joins voxels.

**Result.** Same threshold (0.5 deg), same confidence cut (0.3), same hole fill and majority
filters; only the order differs.

| quantity | value |
|---|---|
| grains, voxel-level (reference) | 2,430 |
| grains, triangle-level (XDM++ order) | 2,416 |
| grains that are each other's best match | 2,385 |
| voxels with the same grain | 99.80% |
| boundary-band voxels with the same grain | 99.58% |

The two definitions disagree on 0.4% of boundary-band voxels, against a 7.8% BBA error. The
reference is not what limits the held-out score; V1 is closed and the reference stays.

**Headroom.** On the held-out layers of beds A and B, 99.0% of boundary-band voxels carry the
grain of the layer just below or just above at the same (x, y). A rule that always picked the
right one of the two would score about 99%; copying the layer below scores 82.7%; the mesh
scores 92.2%. So about 7 points are left. They sit where the two neighbouring layers
disagree, that is, where a boundary crosses between layers, and they depend on predicting
where between the layers it crosses. This is the target for MR4 (surface first, explicit
boundary position) rather than more CGAL settings.
