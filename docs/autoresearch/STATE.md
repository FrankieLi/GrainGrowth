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
2. MR3 (PLAN "MR3"), reference = base (N3): bed A 92.21%, bed B 92.39%.
   Grid on bed A: `--facet-distance` 0.5, 1, 2 um x `--facet-size` 4, 8 um; then `--odt`,
   `--lloyd`, `--perturb`, `--exude` (30-60 s) on the best. Report BBA vs seconds and vs
   sliver share; flat tetrahedra (min dihedral 0) must go before FEM use.
3. Then the full-volume build of the winner (base + `--edge-size 0.004`), all 70 layers
   (`runs/in/full`), for gates and boundary distance.

## Running jobs

None.

## Open owner items

- PLAN approval (metric, gates, beds).
- `shmem add` permission.
- Layer spacing 4 um is taken from the old Ni driver (`fDeltaZ = 0.004`); confirm it holds
  for Anneal0.
