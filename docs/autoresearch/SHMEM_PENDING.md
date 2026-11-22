# shmem facts waiting for permission

`shmem add` is refused in this setup until the owner adds a `Bash(shmem add:*)` allow rule.
Each line below is one fact to add (`shmem add --source llm "<line>"`), oldest first.

- GrainGrowth mesher port (2026-11-22): FrankieLi/CGAL_3.5.1_Modified differs from stock CGAL 3.5.1 only by binary c3t3 I/O, a grid_simplify_point_set backport and g++4.8 fixes; the custom meshing features are in LLNL/Mesh_3/XDM_Mesh; see /Users/sfli/Research/GrainGrowth/docs/PORT_NOTES.md.
- GrainGrowth toolchain: Homebrew is owned by sfli-a, so CGAL 6.2.1, Boost 1.86 and Eigen 3.4 live in /Users/sfli/Research/GrainGrowth/deps; cmake from uv tool; mesher binary build/mesher/xdm_mesh.
- GrainGrowth Anneal0 reference volume: 4 um voxels, 0.5 deg cubic flood fill, 2430 grains, data/anneal0_4um.npz, made by scripts/voxelize_mic.py.
- GrainGrowth mesh autoresearch MR0 (pilot crop, held-out layers): default BBA 92.14% vs copy-layer 82.6%; no junction lines 88.15%; weights sigma 6 um 91.18%; facet distance 1 um 92.36% with 8 split grains; centroid seeds lose 1 grain; see docs/autoresearch/findings_mr0.md.
- GrainGrowth mesh decision D-20261122-N1: MR1 base arm = default + facet topology 2 + facet distance 1 um; see docs/autoresearch/DECISIONS.md.
