# T1g findings: generalized balanced power diagram bed

Branch `feature/boundary-motion-t1g`. Gate: the exactness clauses pass, and the degrees-of-freedom
clause passes on the pooled reading. One state is below the margin there (D-N102, coordinator to
rule). The run takes 11 minutes. D1, D3 and the mesh pipeline ran through the evaluator.

![GBPD bed and its checks](results/t1g_bed.png)

Panels, left to right:
- **Top row:** a mid-z slice of the labels at state 5, with the state 0 boundaries in black. Next,
  the speed variation along each face against its mean speed. Last, per-grain laws fitted to all
  faces but one: error on the held-out face, relative to the RMS speed (dots are states, bars are
  pooled; dashed line is the T1v driven cluster).
- **Bottom row:** swept volume from the velocity integral against the net label exchange. Next,
  cotangent curvature on the face mesh against the exact quadric curvature. Last, the face
  displacement per interval.

Reproduce (about 11 minutes on 3 cores, 146 motion tests pass):

```bash
uv run --group dev python -W ignore scripts/boundary_motion/t1g/run_t1g.py --out runs/t1g
uv run --group dev pytest -q tests/motion
```

- `--from-cache` rewrites the results from `runs/t1g/cache.pkl` in seconds.
- Two full runs and a cache rewrite gave byte-identical `results/t1g_*` (faces, states, dof,
  estimators, gate, png).
- The groundtruth states are in `runs/t1g/gt/gbpd_s{0..5}` (I0 format, with fine labels at 0.8 um).

## Method

- **The diagram.** Grain i owns x where phi_i = (x - s_i)^T A_i (x - s_i) - w_i is smallest. A_i =
  expm(S_i), so each grain has 10 parameters. Faces are quadric patches.
- **Exact kinematics.** On F = phi_i - phi_j = 0 (conventions N23):
  - normal velocity v_n = -(dF/dt) / |grad F|;
  - curvature kappa = -(tr H / |g| - g^T H g / |g|^3), with H = 2 (A_i - A_j).
  - Triple-line and quadruple-point velocities are minimum-norm solutions of the equality
    constraints.
- **Motion.** Every parameter is a drift plus slow "wander" sinusoids (periods 2.5-5 intervals)
  plus fast fluctuation sinusoids (periods 0.4-0.9). The fast part is the A4 short-time fluctuation
  knob.
- **Periodic box (N100).** Each grain has copies shifted by whole periods. In a cut box, every
  quadruple point that crosses a wall adds or removes a face. Only 2 of 13 cut-box draws at about 1
  um per interval kept their face set for 5 intervals, and 0 of 60 at three times those rates. In
  the periodic box, a label-pair face is the union of its copies' pieces inside the box.
- **Face meshes.**
  - Each periodic face is meshed once, whole. A regular triangle lattice in its mean plane is
    lifted onto the exact quadric, then clipped by marching triangles against all competing copies.
  - Clip points are found by bisection on the exact surface. Quadruple points are solved by Newton.
    Rim edges are split 4 times on the exact triple curve.
  - Each in-box translate is then moved and clipped by the walls the same way, with wall-triple
    corners solved exactly.
  - Edge length is 2 um, about 500k triangles per state.
- **Generator.** A body-centred lattice of 2 x 2 x 3 cells, made cubic by a common metric, so the
  unperturbed cells are generic truncated octahedra. Seed jitter 0.02 a, S entries 0.15, weights
  0.003 a^2.
- **Bed seed.** Seed 42 was chosen among draws whose face set did not change at 21 times on a 2 um
  grid. It was picked for speed and curvature, before any check was run.

## Bed

| item | value |
|---|---|
| grains / copies / label-pair faces | 24 / 105 / 144 (24 pairs have two copy faces, because the lattice has 2 cells along z and y) |
| states, events | 6, none (face set constant at 21 times on a 2 um grid; every cell connected; no self faces) |
| face area | median 3850 um^2, smallest 518 um^2 |
| face displacement per interval | RMS 1.99 um, max 7.0 um (v dt / h 0.50 at 4 um) |
| face curvature | 0.0037 per um RMS (face means); vertex values up to 0.017 per um |
| junctions per state | 347-356 triple-line pieces, 144 quadruple points, quadruple-point speed about 5.8 um per interval RMS |

## Gate

| clause | result |
|---|---|
| labels vs fine-mesh inside test, volume within 0.1% | pass. Worst grain is 1.1e-4 (state 5). Voxel mismatch is at most 2.9e-5 (chord flips next to faces); 0-3 broken scan rays per state. |
| displacement integral vs swept volume, within 1% | pass. Relative RMS is 0.51% over 720 face intervals; median 0.23% on large faces; worst face 0.24 um displacement-equivalent. |
| curvature vs cotangent operator, within 1% | pass. Vertex relative RMS is at most 7.6e-5; face means 6.0e-5. |
| 10-parameter law fails on the held-out face by more than the T1v driven margin (0.98) | pass pooled (1.23). Per state 0.97, 0.65, 1.40, 1.53, 1.43, 1.16: state 1 is below (N102). |
| along-face speed variation shown | std along the face is 0.43 of the RMS face speed (median), 0.93 at p90 |
| runs in minutes | 11 minutes (topology 13 s, intervals 490 s, states 85 s, estimators 23 s) |
| D1, D3 and the mesh pipeline through the evaluator | 1440 face intervals and 1728 face states (D3 reported 1363); no truth face missing |

How each check was run:
- **Inside test:** scanline rasterization of the mesh (`fronttrack.labels`) on the 0.8 um grid,
  against the formula labels.
- **Swept volume:** composite Gauss-Legendre in time (4 x 3 nodes) for D = int flux / area dt and V
  = int flux dt. This is checked against the net exchange of 0.8 um voxels per grain pair, counted
  at 9 times per interval. Voxels outside the band that can change label were checked to stay put:
  0 changed.

## Degrees of freedom

| law fitted to the other 143 faces | parameters (rank) | held-out error / RMS speed, per state | pooled |
|---|---|---|---|
| 1 per grain: weight rate (the N37 law) | 24 (23) | 0.88-1.01 | 0.93 |
| 4 per grain: seed and weight rates | 96 (95) | 0.65-0.82 | 0.72 |
| 10 per grain: all rates, minimum norm, on face means | 240 (144) | 0.65-1.53 | 1.23 |
| 10 per grain, on 30 point speeds per face | 240 (238) | 5e-13 to 8e-13 | 7e-13 |
| T1v driven cluster (N41) / T1 compatible cluster (N37) | | 0.98 / 6e-15 | |

What the table shows:
- **Face means are free.** The bed's kinematics is a linear map from 10 rates per grain to speeds;
  the check of that map is exact to 6e-14. Its face-mean form has full row rank, 144 of 144.
- **No held-out face is determined by the others.** Each face's row keeps 4.0-5.0% of its norm
  outside the span of the other rows (median 6-9%). So no per-grain law, of any form linear in
  these rates, pins a held-out face mean.
- **Point speeds do pin it.** Fitted to point speeds along the faces, the same law predicts
  held-out means to round-off. An estimator that resolves speed along faces could identify the
  238-number law; one that uses face means cannot.
- **Why the minimum-norm number varies.** The minimum-norm prediction is one arbitrary member of an
  unconstrained family, so its per-state value scatters (0.65 to 1.53). The pooled reading and the
  rank are the robust statements.

## Estimators on the bed (h 4 um cubic, centre sampling of the exact diagram, placements 3 and 4)

| arm | truth RMS | RMS [95% CI] | relative | median abs error | without rows over 10 um | T1v driven (S1) |
|---|---|---|---|---|---|---|
| D1 l1local (displacement, um) | 2.04 | 0.227 [0.200, 0.254] | 11% | 0.093 | 0.227 | 0.073 |
| mesh lap ray, s 0.5 h (displacement, um) | 2.04 | 2.28 [0.28, 4.91] | 111% | 0.090 | 0.339 (3 rows removed) | 0.078 |
| D3 off r 2 h (curvature, per um) | 0.0039 | 0.0052 [0.0046, 0.0059] | 135% | 0.0014 | | 0.0023 (truth 0.0061) |

- **D1 does worse here than on the T1v driven cluster.** The faces are smaller and move further
  relative to their size: median area 3850 um^2, junction wedges of order d^2 L. Even the direct
  exchange on the 0.8 um grid, without sub-steps, is about 6% off on a 1500 um^2 face.
- **The mesh ray arm fails on wrap-around faces.** Faces (9, 12) and (3, 6) are split across the
  periodic walls into patches at opposite walls. Rays from one state's patch reach another patch:
  errors of 11, 23 and 127 um. The arm has no ray-length cap; an Anneal0 face cut by the sample
  boundary into separate patches would hit the same failure.
- **D3 cannot resolve this curvature at h 4.** GBPD faces are weakly curved, with face R about 500
  um and R/h about 130. Correlation with truth is 0.53, and 21% of face states have no valid D3
  point.

## Built

| piece | where |
|---|---|
| GBPD diagram with periodic copies, trajectories, exact labels, generator | `python/ggm/motion/gbpd.py` (`GBPD`, `make_bed`) |
| exact face meshes (lifted lattice, exact clipping, corners, rim refinement, whole-face pass then wall clipping) | `gbpd.py` (`mesh_face`, `clip_to_box`, `face_meshes`, `snapshot`) |
| exact v_n, kappa, triple lines, quadruple points, time integrals | `gbpd.py` (`vertex_fields`, `triple_lines`, `quad_points`, `interval_integrals`) |
| groundtruth states and a VirtualExperiment that samples the exact diagram | `gbpd.py` (`to_state`, `exact_experiment_class`) |
| checks: label exchange, per-grain rate design | `gbpd.py` (`exchange_volumes`, `rate_design`) |
| run, gate, plot | `scripts/boundary_motion/t1g/run_t1g.py` |
| tests (sphere signs, finite-difference velocity, Voronoi reduction, copy filter, inside test, state round trip, quadruple-point velocity) | `tests/motion/test_gbpd.py`, 6 tests |

No shared module was changed. Decisions D-20261130-N100 to N103.

## Open

- **Speed.** v dt / h is 0.50, not 1. Faster draws of the generator changed topology within 5
  intervals. A bed at v dt / h near 1 needs either recorded events or a shorter run.
- **Curvature.** It is weak (R/h about 130). Stronger anisotropy makes cells non-convex and changes
  topology quickly. Use T1v driven or T0 shapes for curvature.
- **Double patches.** 24 label pairs are two copy faces, because there are 2 cells along z and y. A
  3 x 3 x 3 lattice (54 grains) would remove this, but exceeds 30 grains.
- **Mesh ray arm.** It needs a ray-length cap or per-patch pairing (for M1).
- **Patch displacement truth.** Per-triangle displacement is NaN (no material points on a re-lifted
  lattice). Patch velocity and curvature are exact.
- **Mesh resolution.** Mesh edges are 2 um, not 10-20 times finer than h. The checks show this is
  enough for the face and grain integrals.

## Literature

- Petrich, Staněk, Wang, Westhoff, Heller, Kuchler, Karbach, Grosse, Ebner, Schmidt et al.,
  *Reconstruction of grains in polycrystalline materials from incomplete data using Laguerre
  tessellations* / GBPD fits to 3DXRD data, Front. Mater. 2021.
  https://doi.org/10.3389/fmats.2021.760602
- Alpers, Fiedler, Gritzmann, Klemm, dynamic grain models with time-varying generalized power
  diagrams, Phil. Mag. 2023 (no verified link).
- Telley, Liebling, Mocellin, the Laguerre model of grain growth, 1992-1996 (Phil. Mag. B; no
  verified link).
- Weisz-Patrault et al., dynamic Laguerre tessellations for grain growth, Mech. Ind. 2020 (no
  verified link).
- Jung and Redenbach, arXiv 2303.15275. https://arxiv.org/abs/2303.15275
- Ballani, arXiv 2601.18593. https://arxiv.org/abs/2601.18593
