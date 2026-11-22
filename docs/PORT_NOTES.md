# Port notes: XDM_Mesh (CGAL 3.5.1) to CGAL 6.2

Old code: `LLNL/Mesh_3` (XDM_Mesh and libXDM, 2010 to 2013), built against
`FrankieLi/CGAL_3.5.1_Modified`. New code: `mesher/src/xdm_mesh.cpp` (CGAL 6.2.1).

## 1. What the CGAL fork changed

The fork's history has its own "original 3.5.1" commit (3614488). It differs from the
official `releases/CGAL-3.5.1` tag in three headers only. The two later commits add small
fixes. All of it, ignoring `$Id$` lines and whitespace:

| change | files | status in CGAL 6.2 |
|---|---|---|
| binary and ASCII c3t3 I/O: `operator<<`/`>>` for the cell bases and the c3t3, `c3t3.clear()` | `Mesh_cell_base_3.h`, `Mesh_3/Mesh_surface_cell_base_3.h`, `Mesh_complex_3_in_triangulation_3.h` | built in: `CGAL::IO::save_binary_file` / `load_binary_file` |
| `grid_simplify_point_set` backported from 3.6.1 (property-map version) | `grid_simplify_point_set.h` | built in |
| g++ 4.8 fixes (`this->`, explicit cross product) | `Delaunay_triangulation_3.h`, `Regular_triangulation_3.h`, `Mesh_3/Refine_*.h`, `AABB_intersections/nearest_point_triangle_3.h` | not needed |

So the fork holds no meshing algorithm of its own. The custom work is in XDM_Mesh.

## 2. Custom features in XDM_Mesh and where they went

Reading the table: one row per feature of the old `MeshGenerator` pipeline. "Old" names the
file. "New" names the CGAL 6 facility and the `xdm_mesh` option.

| feature (old) | what it did | new |
|---|---|---|
| junction protecting balls (`XDM_Data::MakeBndPoints`, `XDM_make_mesh_3`, `XDM_protecting_ball.h`, `XDM_mesh_triangulation_3` vertex with a radius) | a voxel cube with 3 or more grains marks a triple or quad junction. Its centre becomes a weighted point (radius 0.3 voxel), inserted first with dimension 1, so refinement cannot cut the junction | `Detect_features_in_image` finds the same cubes, joins them into polylines and protects them with balls (`--features detect`, the default). `Mesh_domain_with_polyline_features_3` replaces the custom vertex base |
| junction point smoothing (`BoundaryPointProcessor`: smoothing length, spacing, min edge) | smooths and resamples the junction points before insertion | not built in. `--features-file` takes any polylines, so a smoothing step can run in Python and feed the mesher (autoresearch item S1) |
| label interpolation (`XDM_Data::TrilinearLabelInterpolation`, `XDM_data_function_wrapper`) | at a point, trilinearly interpolate the 0/1 indicator of each nearby label and take the largest | CGAL's labelled trilinear interpolation, the default of `create_labeled_image_mesh_domain`. Same rule |
| grain-centroid seeds (`MakeTopologyPreservingPoints`, `Construct_initial_topology_preserving_points`) | one interior point per grain at its voxel centroid, so no grain is lost | `--init centroid` (now checked: a seed is dropped if the centroid falls outside its own non-convex grain). `--init image` (default) uses CGAL's `Construct_initial_points_labeled_image`, which seeds every connected component on its surface |
| facet criterion `BYB::Facet_on_surface_or_edge_criterion` (Boltcheva, Yvinec, Boissonnat) | a boundary facet is bad unless all its vertices lie on surfaces or junctions | `facet_topology` (`--facet-topology 1` or `2`) |
| `refine_mesh_3` with exudation off | sliver exudation was switched off | optimizers are off by default; `--odt`, `--lloyd`, `--perturb`, `--exude` (seconds) |
| `.dx` reader (`XDM_Mesh_IO.h::ReadDxFile`) and stdin prompts | grain IDs, x fastest, one voxel of -1 padding | `--input file.dx --dx-dims nx ny nz --dx-voxel fx fy fz` (padding becomes label 0). Main input is now `.inr` from `scripts/make_inputs.py` |
| outputs: binary c3t3, `out.mesh`, `BndID_2_GrainID_File.txt`, `GrainID2CellIDMap.txt` | | `<out>.binary.cgal`, `<out>.mesh` (medit), `<out>.patches.tsv` (grain pair per boundary patch, with facet counts), `<out>.xmesh` (plain binary for Python), `<out>.features.polylines.txt` (the junction lines), `<out>.stats.json` |

New in CGAL 6 and exposed: Gaussian label weights (`--weights`, made by
`scripts/make_inputs.py --sigma`; the CGAL function needs ITK, so `python/ggm/weights.py`
reimplements it), the global optimizers, and a fixed random seed (`--seed`).

## 3. Not ported yet

The analysis programs that read the old binary meshes: `BoundarySurfaceAnalysis`,
`ExtractTripleLines`, `ExtractGeometry`, `GenerateSecondaryIDVtk`, `VoronoiReconstruction`,
`BoundaryDistTest`, `GrainCurvatureEst.h`, `MeanCurvatureNormal.h`, `XDM_Monge.h`,
`BoundaryMotion`, `GrainGrowthAnalysis`. They use the CGAL 3.5.1 c3t3 API. They come next,
after the mesh itself is settled by the autoresearch loop. `ExtractTripleLines` is partly
replaced already: the junction lines are written by the mesher.

## 4. Grain definition (mic to voxels)

The old pipeline (`MicAnalyzer/Src/main.Ni.mesh.cpp`, `CMicVolume::DefineConnectivity`; and
`XDM++` `ReconstructVolume` plus `GetConnectedComponents`) joins neighbouring triangles,
within a layer and between layers, whose misorientation is below 0.5 deg (cubic symmetry).
It then applies majority filters and rasterizes to 4 um voxels. `python/ggm/voxelize.py`
does the same steps in the other order: rasterize each layer to 4 um pixels, then join
6-neighbours below 0.5 deg, drop components under 8 voxels, fill holes from the nearest
grain, apply two 3x3x3 majority filters. Anneal0 gives 2,430 grains. A triangle-level
check is autoresearch item V1.

## 5. Build

Homebrew on this Mac is owned by another account, so dependencies live in `deps/`
(not committed): CGAL v6.2.1 (git), Boost 1.86 headers, Eigen 3.4, a small
`deps/boost-cmake/BoostConfig.cmake` shim (CMake 4 has no FindBoost). No MPFR, so CGAL uses
Boost.Multiprecision (`CGAL_DISABLE_GMP`). No TBB, so meshing is sequential. See the
RUNBOOK, section "Environment".
