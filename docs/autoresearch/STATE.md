# Mesh autoresearch: saved state

Read this first after any restart or wake. Under 120 lines; rewrite, do not append. Then read
"Keeping the main context small" in RUNBOOK.md, and only the runbook section for the step.

| what | where |
|---|---|
| plan, metric, test beds | docs/autoresearch/PLAN.md |
| how to run a step | docs/autoresearch/RUNBOOK.md |
| decisions | docs/autoresearch/DECISIONS.md |
| finished steps (archive, grep only) | docs/autoresearch/STATE_HISTORY.md |
| shmem facts waiting for permission | docs/autoresearch/SHMEM_PENDING.md |
| port notes | docs/PORT_NOTES.md |

## How to restart

1. `cd /Users/sfli/Research/GrainGrowth && git status && git log --oneline | head -3`.
2. `shmem ask "What was the last mesh autoresearch step and its result?" | head -30`.
3. If `data/anneal0_4um.npz` or `runs/in/` is missing (not committed), rebuild them
   (RUNBOOK "Environment"; inputs: PLAN "Test beds").
4. Do "Next action".

## Next action

1. MR6 DONE (findings_mr6.md, decision N7): learned gap rule "zl quad" is the held-out
   reference (A 95.24%, B 95.39%; zp cubic 94.52/94.65). Code: scripts/autoresearch/mr6/.
   About 3.7 points left to the ~99% ceiling; bigger models of the same features tie.
2. Next loop ideas: add orientation (misorientation between the voxel's neighbours and each
   candidate), or a patch model (small CNN-like filter over the candidate's field). Both need
   new features, not more capacity.
3. Owner questions still open: PLAN approval (D-N0); surface-first build for smoothness;
   port the analysis programs (the boundary-motion thread works on this in its own worktree).
4. Agents use their own git worktree (CLAUDE.md). This mesh thread was allowed to finish MR6
   in the main checkout; later mesh work should start in a worktree.

## Running jobs

None.

## Open owner items

- PLAN approval (metric, gates, beds).
- `shmem add` permission.
- Layer spacing 4 um is taken from the old Ni driver (`fDeltaZ = 0.004`); confirm it holds
  for Anneal0.
