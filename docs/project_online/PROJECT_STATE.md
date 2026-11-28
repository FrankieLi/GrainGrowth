# Grain Growth Measurement: project state handoff

Written 2026-11-28 (UTC) from the online Claude project "Grain Growth Measurement", so that a
new project can be started from this local folder. This file records the project-level state.
The mesher autoresearch loop keeps its own live state in `docs/autoresearch/STATE.md`; that
file wins over this one wherever they differ.

## Goal

Measure grain growth from 3D volumetric orientation maps. The maps give the grain boundaries.
The aim is to track how boundaries move between anneal states, and to compare the measured
motion with predicted motion. Boundary velocity and curvature are read off a mesh. So the
mesh must place each boundary where the data says it is, keep every grain and every
grain-to-grain contact, and not add shape that is not in the data (for example voxel
staircases, which add false curvature).

## Where to read next

| file | what it holds |
|---|---|
| `docs/autoresearch/STATE.md` | the live state of the autoresearch loop: next action, running jobs, open owner items. Read first. |
| `docs/autoresearch/PLAN.md` | the plan: goal, terms, the fidelity metric (held-out boundary-band accuracy, BBA), gates G1 to G4, the test beds, the macro-rounds |
| `docs/autoresearch/RUNBOOK.md` | how one step is run, and the context and memory (shmem) rules |
| `docs/PORT_NOTES.md` | how the old XDM_Mesh (CGAL 3.5.1) was ported to CGAL 6.2 (`mesher/src/xdm_mesh.cpp`) |
| `docs/autoresearch/findings_mr0.md` | MR0: pilot and metric setup |
| `docs/autoresearch/findings_mr1.md` | MR1: label field (H1, H2) and the base arm |
| `docs/autoresearch/DECISIONS.md` | decisions with ids (D-<date>-N<k>) |
| `docs/autoresearch/SHMEM_PENDING.md` | memory facts that could not be saved yet (see blocker) |
| `docs/autoresearch/STATE_HISTORY.md` | finished steps; not needed on a restart |

## Current position (2026-11-28)

- **MR0 done.** Metric and test beds set up. Copy-layer baseline is about 82.7% BBA.
- **MR1 done.** The base arm is the default mesher plus `--facet-topology 2 --facet-distance 0.001`
  (facet distance 1 um). It scores 92.21% BBA on test bed A and 92.39% on test bed B. It cuts
  split grains from about 55 to 2 to 4, and boundary distance p95 from 4.7 to 3.5 um.
  - H1 (Gaussian label smoothing) is refuted for now. It lowers the staircase index but costs
    1.2 to 1.3 BBA points; at sigma 2 to 4 um the junction protection does not terminate.
  - H2 (shape-based interpolation along z) is refuted. It scores 90.37% and fails gate G2.
  - Decision D-20261128-N2: the base arm is the MR2 reference.
- **MR2 is next (started by the mesher thread; the local STATE.md, last written 22:43 UTC,
  lists no running jobs).** Junction line smoothing and sizing, with the base arm as reference.
  Planned arms: detected junction lines as they are; smoothed and resampled polylines (moving
  average 2, 4, 8 um, via a new script that reads `mesh.features.polylines.txt` and writes a
  `--features-file`); `--edge-size` 1, 2, 3 voxels; weights sigma 4 um with `--edge-min` 0.002
  and 0.004. Sweep runner: `scripts/autoresearch/sweep.py` with an arms JSON.

## Open owner items (from STATE.md)

- Approve the fidelity metric, gates and test beds in PLAN.md (decision D-20261122-N0 is
  still "proposed").
- Give `shmem add` permission (see the blocker below).
- Confirm that the 4 um layer spacing (taken from the old Ni driver, `fDeltaZ = 0.004`) holds
  for Anneal0.

## How to restart in a new project

1. `cd /Users/sfli/Research/GrainGrowth && git status && git log --oneline | head -3`.
2. Read `docs/autoresearch/STATE.md`, then the "Keeping the main context small" section of
   RUNBOOK.md.
3. `shmem ask "What was the last mesh autoresearch step and its result?" | head -30`.
4. If `data/anneal0_4um.npz` or `runs/in/` is missing (they are not committed), rebuild them
   (RUNBOOK "Environment"; inputs in PLAN "Test beds").
5. Do the "Next action" in STATE.md.

## Threads in the online project

1. "Help me work out a plan for a project": produced the plan above. Idle.
2. "Modernize mesher and start autoresearch": runs the loop on the machine `ilium` through a
   Claude Code Remote Control session in this folder. It was moving on to MR2 when this file
   was written.

## Open blocker

`shmem add` is refused by the Claude Code auto-mode guard. Nine facts are queued in
`docs/autoresearch/SHMEM_PENDING.md`. To fix it:

1. Add `"Bash(shmem add:*)"` to `permissions.allow` in `~/.claude/settings.json`.
2. Possibly soften the rule "never shmem add" in the global `~/.claude/CLAUDE.md`.
3. Then replay the queued facts from `SHMEM_PENDING.md`.

## Note on this folder

`docs/project_online/findings_mr0.online.md` is an older copy of `findings_mr0.md` from the
online project. The copy in `docs/autoresearch/` is newer; it only adds a definition of BBA.
The older copy can be deleted.
