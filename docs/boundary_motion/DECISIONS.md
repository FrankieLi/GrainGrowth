# Boundary motion: decisions

Append-only (merge=union). Numbering continues the repository's D-<date>-N<k>. Mirrored in the
Decision log Claude doc. "Owner" rows were answered by Frankie in the plan doc on 2026-11-30.

| id | date | decision | who | where |
|---|---|---|---|---|
| D-20261130-N8 | 2026-11-30 | Plan v2 approved: simulation first, phases 0 to 5, metrics, gates (K1). Includes the owner's comments: groundtruth naming; A4 is long-time smoothness only, with a short-time velocity fluctuation knob in the simulator; scaling sweeps against analytical expectations; groundtruth generator from a known property model | owner | PLAN.md, plan doc |
| D-20261130-N9 | 2026-11-30 | T1 simulator: own minimal Python front tracker, no topology changes (K2) | owner | plan doc |
| D-20261130-N10 | 2026-11-30 | T2 simulator: multiphase threshold dynamics with per-pair mobility and energy; FFT tried first, local real-space kernel if FFT is not needed or too slow; level set as fallback (K3) | owner | plan doc |
| D-20261130-N11 | 2026-11-30 | Simulator velocity laws: curvature-driven and arbitrary prescribed velocities (K4) | owner | plan doc |
| D-20261130-N12 | 2026-11-30 | Measurement model: 4 um cubic voxels first as the baseline; anisotropic 2.3x2.3x4 um and native triangles as sweep axes from R2, their extra bias measured as the difference (K5) | owner | plan doc |
| D-20261130-N13 | 2026-11-30 | Headline metric: mobility recovery per class once T2 exists; face velocity and curvature errors before (K6) | owner | plan doc |
| D-20261130-N14 | 2026-11-30 | Gates as proposed; G-cost adds: every simulation run at most a few hours, never days (K7) | owner | plan doc |
| D-20261130-N15 | 2026-11-30 | Worktrees under /Users/sfli/Research/Worktree, one per experiment; the owner updates the CLAUDE.md line (K8) | owner | plan doc |
| D-20261130-N16 | 2026-11-30 | Track branch feature/boundary-motion off main, absorbing boundary-motion-plan; task branches feature/boundary-motion-<step> (K9) | owner | plan doc |
| D-20261130-N17 | 2026-11-30 | shmem: IceNine method, one `shmem add --source llm` fact per step and per decision (K10) | owner | plan doc |
| D-20261130-N18 | 2026-11-30 | Up to 3 implementers at once; Opus implementers and reviewers by default; Fable 5.2 for complex steps (K11) | owner | plan doc |
| D-20261130-N19 | 2026-11-30 | shmem project marker: the owner ran `shmem init` in the main checkout (project name `graingrowth`) (K12) | owner | plan doc |
| D-20261130-N20 | 2026-11-30 | Anneal1 to Anneal5 .mic files exist; the owner locates them when the loop reaches E1 (Q0) | owner | plan doc |
| D-20261130-N21 | 2026-11-30 | I0 gate, convergence clause amended: naive voxel-face area is 3/2 of the true area at every h (mean of the L1 norm of the normal), so naive D1 carries a constant +1/3 relative bias and its RMS cannot fall with h (1.329 vs 1.339 um). Judged instead on (a) naive bias within 1% of the analytic value, (b) naive scatter falls with h, (c) Crofton-corrected D1 RMS at 2 um below 4 um with disjoint intervals (0.012 vs 0.037 um); all pass. See findings_i0.md | loop (yours to overrule) | PLAN.md I0, findings_i0.md |
| D-20261130-N22 | 2026-11-30 | ggm.orient.cubic_symmetry_quats has 3 wrong quaternions (180 deg about mixed-sign <110>), so misorientation_deg can exceed 62.8 deg. ggm.motion builds its own group with scipy; orient.py left unchanged because the production voxelizer uses it; checking its effect on Anneal0 is a separate follow-up for the owner | loop (yours to overrule) | properties.py, findings_i0.md |
| D-20261130-N23 | 2026-11-30 | Conventions: face (i, j), i < j, normal from i to j; velocity positive when i grows; kappa = k1 + k2, positive with the centre of curvature on j's side, so v = M gamma kappa and R^2 = R0^2 - 4 M gamma t; D3's integral invariant then reads V(r) = (2 pi/3) r^3 - (pi/8) kappa r^4 | loop (yours to overrule) | groundtruth_format.md |
| D-20261130-N24 | 2026-11-30 | Groundtruth format: one .npz (arrays keyed group/name, every group always present) plus a JSON header per state, mm and (z, y, x) as in the repository; an `analytic` header field for closed forms; the virtual experiment needs analytic or fine labels, so T1 must write fine labels beside its mesh; junctions included | loop (yours to overrule) | groundtruth_format.md |
| D-20261130-N25 | 2026-11-30 | Evaluator: weights = truth area; 95% intervals from a bootstrap over runs (seeds), then faces; single-face beds get intervals from 8 random sub-voxel placements; surface truth is analytic where available. pytest and matplotlib join a uv dev group; tests live in tests/ | loop (yours to overrule) | evaluate.py, pyproject.toml |
| D-20261130-N26 | 2026-11-30 | T0, T1 and O1 (orient fix) run in parallel as subagents of this loop session, each in its own worktree (coordinator's request); T1 on Fable 5.2 as a complex step (D-N18), T0 and O1 on Opus; decision ids reserved to avoid collisions: T0 N27-N29, T1 N30-N34, O1 N35-N36; implementers report shmem facts in their findings and the loop queues them | loop (yours to overrule) | PLAN.md |
