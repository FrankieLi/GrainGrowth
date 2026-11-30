# Boundary motion: saved state

Read this first after any restart. Rewrite it, do not append. Keep it under 120 lines.
Older notes: STATE_HISTORY.md.

| what | where |
|---|---|
| plan (full) | Claude doc https://claude.ai/artifact/ThTx4T7phbVFEVGKMmSgUR |
| plan sections per step | docs/boundary_motion/PLAN.md |
| decisions | docs/boundary_motion/DECISIONS.md (next free id: D-20261130-N51, N39-N50 reserved for T1v, D1, D3) |
| derivations, 2021 study | docs/boundary_motion/ANALYSIS.md |
| formats (groundtruth, property model, measured volume) | docs/boundary_motion/groundtruth_format.md |
| findings | findings_bm0.md, findings_i0.md, findings_t0.md, findings_t1.md, findings_o1.md; slim results in results/ |
| artifacts | Progress https://claude.ai/artifact/Be6h5uhCZVyEZDk4nxiuWb, Decision log https://claude.ai/artifact/JqQuG9AMDGK9DqqYQzQf81 |

Track branch `feature/boundary-motion` (local, not pushed), worktree
`/Users/sfli/Research/Worktree/gg-bm` (`data`, `deps` symlinked from the main checkout).
Python: `uv run --group dev ...` from the worktree root; tests `uv run --group dev pytest -q tests`.

## Position (2026-11-30)

- Phase 0 done (I0). Phase 1: T0 and T1 merged; T1v is next. Side task O1 merged.
- T0 (8bc8711): analytic bed, 5 shapes (sphere, cylinder, plane, torus, saddle) and 3 flows
  (shrinking sphere, shrinking cylinder, translating plane), 23 states; G1-G6 plus record
  checks pass; `scripts/boundary_motion/t0/run_bed.py`, about 40 s; findings_t0.md.
- T1 (ab33c02): front tracker `python/ggm/motion/fronttrack/`, five geometries in 3-12 s
  each, fine labels 0.8 um int16 (exact at 4 um centre sampling); gate passes;
  `scripts/boundary_motion/t1/run_t1.py`, about 60 s; findings_t1.md.
- O1 (2820f93): ggm.orient cubic group fixed; Anneal0 labels bit-identical, so MR4/MR6 stand.
- 69 tests pass on the track branch. Track branch is local, not pushed.
- `.shmem/project` (graingrowth) is committed on the track branch; the main checkout has the
  same file untracked, so a later merge into main must remove that copy first.

## Running

- T1v, D1, D3 in parallel (worktrees gg-bm-t1v, gg-bm-d1, gg-bm-d3).

## Next action

1. T1v: verify T1 (G-sim: convergence in time step and mesh size, volume conservation,
   120-degree junction angles under equal energies, MacPherson-Srolovitz per grain), plus
   the open items: triangle quality 0.24-0.32 in the junction cases; unequal M or gamma
   untested; the independent-speed Voronoi variant folds after 3 states at 8 um edges.
2. Then R1, D1, D3 per the plan (beds from T0 and T1v).

## Waiting on the owner

- CLAUDE.md worktree line (D-N15).
- N37 (accepted by the coordinator; Frankie may overrule): Voronoi bed kept, T1v tries
  independent speeds on curved faces.
- Overrule or keep any loop decision N21-N37.
