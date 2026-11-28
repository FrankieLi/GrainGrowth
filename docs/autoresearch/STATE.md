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
2. MR2 (PLAN "MR2"), reference = base arm (N2): bed A base BBA 92.21%, bed B 92.39%.
   Arms: detected junction lines as they are; smoothed and resampled polylines
   (moving average 2, 4, 8 um; new script that reads `mesh.features.polylines.txt` and
   writes a file for `--features-file`); `--edge-size` 1, 2, 3 voxels; weights sigma 4 um
   with `--edge-min` 0.002 and 0.004 (MR1 runs at sigma 2-4 did not terminate).
   Sweep runner: `scripts/autoresearch/sweep.py` with an arms JSON.

## Running jobs

None.

## Open owner items

- PLAN approval (metric, gates, beds).
- `shmem add` permission.
- Layer spacing 4 um is taken from the old Ni driver (`fDeltaZ = 0.004`); confirm it holds
  for Anneal0.
