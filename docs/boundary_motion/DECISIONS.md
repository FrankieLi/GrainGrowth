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
