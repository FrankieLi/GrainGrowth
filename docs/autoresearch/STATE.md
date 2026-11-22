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

1. WAITING FOR THE OWNER: approve the fidelity metric and test beds in PLAN.md (D-N0), and
   allow `shmem add` (then add the lines in SHMEM_PENDING.md and empty it).
2. MR1 (PLAN "MR1"), base arm per D-N1. Part 1: rerun the MR0 arms on bed A
   (`runs/in/bedA_even`). Part 2: H2 shape-based z interpolation (new module
   `python/ggm/interp.py`, writes a finer label image for make_inputs) and weights sigma 2 to 8.

## Running jobs

None.

## Open owner items

- PLAN approval (metric, gates, beds).
- `shmem add` permission.
- Layer spacing 4 um is taken from the old Ni driver (`fDeltaZ = 0.004`); confirm it holds
  for Anneal0.
