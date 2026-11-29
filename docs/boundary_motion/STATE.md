# Boundary motion: saved state

Read this first after any restart. Rewrite it, do not append. Keep it under 80 lines.

| what | where |
|---|---|
| why (derivations, the 2021 study, independence) | docs/boundary_motion/ANALYSIS.md |
| plan, claims, metrics, gates, steps | docs/boundary_motion/PLAN.md |
| derivations with figures | Claude doc: https://claude.ai/artifact/4pCFG8yNSHpF4Z9gCqDdcD |
| mesh loop (the input to this work) | docs/autoresearch/STATE.md |
| rules for agents | CLAUDE.md in the main checkout |

Branch `boundary-motion-plan`, worktree `.worktrees/boundary-motion-plan`.

## Position (2026-11-29)

- The analysis and the plan are written. **Nothing has been run.** No code exists for this
  work yet.
- The plan is **proposed**. It waits for the owner (PLAN "Open owner items").
- These three files were written by a cloud session that cannot run git here. They are
  **not committed**.

## Next action

1. Commit the three files on this branch (a local agent or the owner):
   `git add docs/boundary_motion && git commit -m "Boundary motion: analysis, plan, state"`.
2. WAITING FOR THE OWNER: approve PLAN (D-20261129-B0 to B2) and answer Q1 to Q6.
3. Then BM0 (inventory of states) and BM1 (null pair on Anneal0, synthetic bed). BM1 needs
   only Anneal0 and the production mesh, so it can start before the other states exist.

## Running jobs

None.

## Notes for the next agent

- Never rank a method by a velocity-curvature statistic (PLAN "Metrics").
- Eight shmem facts for this work are queued at the end of `docs/autoresearch/SHMEM_PENDING.md`
  **in the main checkout** (uncommitted, written before CLAUDE.md set the worktree rule). They
  are not on this branch. The owner decides whether to replay them from there or move them here.
- The branch was cut from `778dceb`. `main` has moved since (CLAUDE.md was added).
