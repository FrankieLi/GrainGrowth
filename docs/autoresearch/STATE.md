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

1. WAITING FOR THE OWNER: approve the fidelity metric and beds (D-N0); `shmem add` permission
   (allow rule `Bash(shmem add:*)`, or "remember this" in the thread); then add the lines in
   SHMEM_PENDING.md and empty it.
2. MR5 part V1 (PLAN "MR5"): triangle-level grain definition vs the voxel-level reference;
   no meshing. Cheap; tells whether the reference limits BBA (MR1-MR3 all within 0.3 points).
3. MR4 (surface first, H6): a Fable 5.2 agent, 3 h budget; uses `--features-file` and a
   smoothed multi-label surface; target = beat base BBA or match it with lower staircase.
4. Owner item: port the analysis programs (curvature, boundary motion) to CGAL 6, reading
   `mesh.binary.cgal` / `mesh.xmesh` (PORT_NOTES section 3).

Production arm (N4) and full build: findings_full_prod.md (all gates pass).

## Running jobs

None.

## Open owner items

- PLAN approval (metric, gates, beds).
- `shmem add` permission.
- Layer spacing 4 um is taken from the old Ni driver (`fDeltaZ = 0.004`); confirm it holds
  for Anneal0.
