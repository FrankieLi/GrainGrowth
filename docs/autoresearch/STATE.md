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
2. MR4 DONE (findings_mr4.md, decision N5): zp cubic is the held-out reference
   (A 94.52%, B 94.65%). Inputs: `scripts/autoresearch/mr4/make_zp_inputs.py`.
   Caveats: split grains 2 -> 10 on A; staircase index only 0.106 -> 0.093; p95 unchanged.
3. Full build with zp 2 um upsampling + production arm: `runs/full/prod_zp` (running or done;
   compare with `runs/full/prod`, findings_full_prod.md).
4. Owner questions: is a true surface-first build still wanted for smoothness (staircase
   barely moves)? Port the analysis programs next?
5. Next loop ideas on the 5 points of headroom left (ceiling about 99%): learn the gap
   prediction (train on keep-every-2 of the seen data itself, e.g. predict layer k from
   k-1 and k+1 within the full volume, which needs no held-out truth), tune cap/sigma/a on A.

## Running jobs

None.

## Open owner items

- PLAN approval (metric, gates, beds).
- `shmem add` permission.
- Layer spacing 4 um is taken from the old Ni driver (`fDeltaZ = 0.004`); confirm it holds
  for Anneal0.
