# shmem facts waiting for permission

`shmem add` is refused in this setup until the owner adds a `Bash(shmem add:*)` allow rule.
Each line below is one fact to add (`shmem add --source llm "<line>"`), oldest first.

- GrainGrowth mesher port (2026-11-22): FrankieLi/CGAL_3.5.1_Modified differs from stock CGAL 3.5.1 only by binary c3t3 I/O, a grid_simplify_point_set backport and g++4.8 fixes; the custom meshing features are in LLNL/Mesh_3/XDM_Mesh; see /Users/sfli/Research/GrainGrowth/docs/PORT_NOTES.md.
- GrainGrowth toolchain: Homebrew is owned by sfli-a, so CGAL 6.2.1, Boost 1.86 and Eigen 3.4 live in /Users/sfli/Research/GrainGrowth/deps; cmake from uv tool; mesher binary build/mesher/xdm_mesh.
- GrainGrowth Anneal0 reference volume: 4 um voxels, 0.5 deg cubic flood fill, 2430 grains, data/anneal0_4um.npz, made by scripts/voxelize_mic.py.
- GrainGrowth mesh autoresearch MR0 (pilot crop, held-out layers): default BBA 92.14% vs copy-layer 82.6%; no junction lines 88.15%; weights sigma 6 um 91.18%; facet distance 1 um 92.36% with 8 split grains; centroid seeds lose 1 grain; see docs/autoresearch/findings_mr0.md.
- GrainGrowth mesh decision D-20261122-N1: MR1 base arm = default + facet topology 2 + facet distance 1 um; see docs/autoresearch/DECISIONS.md.
- GrainGrowth mesh autoresearch MR1 (bed A held-out): base arm (facet topology 2, facet distance 1 um) BBA 92.21% vs default 92.03% and copy-layer 82.71%, split grains 2 vs 54; confirmed on bed B 92.39% vs 92.18%; see docs/autoresearch/findings_mr1.md.
- GrainGrowth mesh autoresearch MR1 H1 refuted: Gaussian label weights sigma 6-8 um cost 1.2-1.3 BBA points on bed A; sigma 2-4 um with junction protection did not finish in 20 min.
- GrainGrowth mesh autoresearch MR1 H2 refuted: shape-based z interpolation x2 gives BBA 90.37% on bed A and adjacency Jaccard 0.907 (fails gate G2); python/ggm/interp.py.
- GrainGrowth mesh decision D-20261128-N2: base arm is the MR2 reference; MR2 = junction lines next.
- GrainGrowth mesh autoresearch MR2 (bed A): smoothed junction polylines (sigma 2-8 um) make CGAL feature protection stall; edge size 4 um ties on BBA (A 92.26%, B 92.41%) but cuts boundary p95 from 3.55 to 3.29 um; weights + edge-min 4 um lose 7 grains; see docs/autoresearch/findings_mr2.md.
- GrainGrowth mesh decision D-20261128-N3: reference arm stays base; full builds use --edge-size 0.004; MR3 next.
- GrainGrowth mesh autoresearch MR3 (bed A): BBA flat 92.06-92.32% over facet distance/size and optimizers; finer facets cut boundary p95 3.55->2.86 um; perturb+exude cut slivers 1.6%->0.37%; ODT/Lloyd split grains; see docs/autoresearch/findings_mr3.md.
- GrainGrowth mesh decision D-20261128-N4: production arm = topology 2, facet distance 1 um, facet size 4 um, edge size 4 um, perturb 60 s, exude 60 s.
- GrainGrowth full Anneal0 mesh (production arm D-N4): 2430/2430 grains, Jaccard 0.990, 5.59M tets, slivers 0.30%, boundary distance mean 1.29 um p95 2.23 um, 174 s, 2.8 GB; runs/full/prod; see docs/autoresearch/findings_full_prod.md.
- GrainGrowth mesh autoresearch MR5 V1: triangle-level (XDM++ order) vs voxel-level grain definition agree on 99.80% of voxels and 99.58% of boundary-band voxels (2416 vs 2430 grains); reference is not the BBA limit; held-out ceiling about 99% (label of layer above or below); see docs/autoresearch/findings_mr5_v1.md.
- GrainGrowth mesh autoresearch MR4 (H6, boundaries placed between layers): python/ggm/zpredict.py fills each gap with a layer predicted from per-grain 2D signed distance clipped to +-1 voxel, blurred sigma 0.8 voxel, cubic in z (a 0.1), then base mesher on the 4 um image; BBA bed A 94.52% vs base 92.21%, bed B 94.65% vs 92.39%, all gates pass (Jaccard 0.952, slivers 1.5%, 41 s, 0.8 GB), split grains 10 vs 2 on A; no C++ change; see docs/autoresearch/findings_mr4.md.
- GrainGrowth full build with zpredict 2 um upsampling: fails G1 (2428/2430 grains), Jaccard 0.975, 41 split; full builds keep the plain production arm (decision D-20261128-N6); see docs/autoresearch/findings_full_prod.md.
- GrainGrowth mesh autoresearch MR6 (learned gap prediction): quadratic softmax score over 5 candidate grains (3 clipped-field scales + fit confidence) trained only outside the A/B x-y crop; BBA bed A 95.24% vs zp cubic 94.52%, bed B 95.39% vs 94.65%, gates pass; decision D-20261129-N7; see docs/autoresearch/findings_mr6.md.
