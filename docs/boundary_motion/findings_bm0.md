# BM0: inputs and inventory (2026-11-29)

Scripts: `scripts/boundary_motion/bm0/` (run from the repository root with the main
checkout's `.venv/bin/python`). Nothing was meshed or voxelized anew.

## States on this machine

| state | .mic | voxelized | production mesh |
|---|---|---|---|
| Anneal0 | `/Users/sfli/Research/CMU/Ni/Anneal0.mic/` (70 layers, files dated Oct 2010) | `data/anneal0_4um.npz` | `runs/full/prod` (main checkout; 2,430 grains, 14,251 patches) |
| Anneal1 to Anneal5 | **not found** | no | no |

A disk search finds only Anneal0. Old technical reports
(`~/Research/Documentations/TechnicalReports/NiGrainGrowth2010/`, `QuadLine/`) show that
Anneal1 and Anneal3 were reconstructed and analysed in 2010 (a boundary-movement figure
Anneal0 to Anneal1; Anneal3 layer maps), so the states existed. They have to come from the
owner or the reconstruction thread. **Every step from BM3 on is blocked until then.**

## Facts of the Anneal0 data

- Layers: 70, `Ni_Anneal0_FullVolume_z1..z70.mic`; a generation-0 side of 0.72 mm,
  generation 7, so triangles have 5.625 um sides. The z column is 0 in every file: the 4 um
  layer spacing is a repository convention, not recorded in the data.
- Extra files: `Ni_Anneal0_FullVolume_IGM.mic` (219 MB, z = 0, same 0.72 mm side) and
  `AfterMeshTest.mic`. Their role is unknown; not used.
- Sample cross-section: area-equivalent radius 497 um (461 to 504 by layer), so a diameter of
  about 1.0 mm. A fitted circle leaves 15 to 24 um rms; the edge radius varies 460 to 545 um
  with angle. Centre drift along the stack: under 0.1 um per layer.
- The exterior is inside the reconstructed region: 30 to 60 triangles per layer lie 560 to
  780 um from the centre, with confidence about 0.13, so the fit area extends well past the
  sample. The lateral surface is usable for registration (A5.2) in Anneal0.
- Layers 22 to 45 differ: radius about 15 um smaller, about 5,000 triangles with confidence
  under 0.5 per layer against about 300 elsewhere, and a shifted triangle extent. A
  reconstruction difference in that block is likely; the cylinder fit should be checked per
  block.
- No end face: the footprint is 0.79 mm² in the first and the last layer. No fiducial mark is
  visible. `~/Research/CMU/MatlabFiles/NiFiducial/` is a direct-beam alignment script, not a
  mark in the sample.

## Open items answered (as far as the data go)

| id | answer |
|---|---|
| Q1 | not settled. Same material, same 4 um layers, a 2010 data set; in-plane 5.6 um triangles here against 2.3 um voxels in 2021, so at least a different reconstruction or resampling. Owner to confirm. |
| Q2 | yes for Anneal0, diameter about 1.0 mm; other states not available |
| Q3 | none; `h` must come from the grains |

## Consequence for the plan

BM1 needs only Anneal0 and can proceed. BM3 to BM7 wait for a second state.
