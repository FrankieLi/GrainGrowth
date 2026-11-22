# GrainGrowth

Measuring grain growth from 3D orientation maps (IceNine .mic): mic layers to a grain-label
volume, to tetrahedral meshes (CGAL 6.2 port of the XDM mesher), to a fidelity score.

- `python/ggm/`: mic reader, segmentation, INR I/O, label weights, mesh reader, fidelity metric.
- `mesher/`: `xdm_mesh` (C++/CGAL 6.2). Build: `cmake -S mesher -B build/mesher && cmake --build build/mesher -j 8`.
- `scripts/`: `voxelize_mic.py`, `make_inputs.py`, `evaluate.py`, `autoresearch/<step>/`.
- `docs/PORT_NOTES.md`: what changed from the CGAL 3.5.1 code.
- `docs/autoresearch/`: PLAN, RUNBOOK, STATE of the meshing autoresearch loop.
