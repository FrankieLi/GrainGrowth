# Mesh autoresearch: runbook

How the main session runs a step. This file holds what stays the same from step to step.
`STATE.md` holds only what is true now. Do not read this file whole on every wake: read
"Keeping the main context small" once, then only the section for the step at hand
(`grep -n "^## " docs/autoresearch/RUNBOOK.md`, then `sed -n` on the range).
Modelled on the IceNine grain-opt runbook (`icenine_py/docs/autoresearch/RUNBOOK.md` on
`feature/grain-opt`).

## Keeping the main context small

1. **Three files, three jobs.** `STATE.md`: now (next action, running jobs, open owner items);
   at most 120 lines; rewritten, not appended to. This file: how. `STATE_HISTORY.md`: what was
   (finished steps, old notes); never read on a wake.
2. **Ask shmem first, then look up; do not carry.** Before reading files to recover a number,
   a past decision or the reason for a choice, ask memory:
   `shmem ask "<question>" | head -30` (a synthesized answer) or
   `shmem query "<keywords>" | head -20` (raw facts, with `--since 1d` or `--source llm` to
   narrow). Then `grep -n` in the findings page or `docs/autoresearch/DECISIONS.md`. Do not read
   a whole findings page, `STATE_HISTORY.md` or a session transcript into the main context.
   Ask shmem also at the start of every session and every wake
   (`shmem ask "What was the last mesh autoresearch step and its result?"`), and before
   starting a step that may repeat an earlier one.
3. **One shmem fact per step**, with the numbers and the file that holds them:
   `shmem add --source llm "GrainGrowth mesh autoresearch <step>: <result>; see <file>"`.
   That fact is what a later session or a parallel agent finds, so it must stand alone: name
   the step, the arm, the test bed, the metric values and the file. Facts are atomic: one
   statement per `shmem add`, with its own keywords (retrieval is by keyword). A decision gets
   its own fact (`"GrainGrowth mesh decision D-<date>-N<k>: ..."`).
   Note: `shmem add` needs the owner's permission in this setup (his global CLAUDE.md allows it
   only on "remember this", and the auto-mode guard enforces that). The owner asked for the
   IceNine practice on 2026-11-22; until a `Bash(shmem add:*)` allow rule exists, a refused
   add is written as a line in `docs/autoresearch/SHMEM_PENDING.md` and the owner is told.
4. **Parallel agents use shmem the same way.** Every implementer brief says: (a) run
   `shmem ask` for the step's arm and test bed before starting, to avoid repeating a run;
   (b) end with one `shmem add` fact of its own result (or a line in `SHMEM_PENDING.md`);
   (c) hand back at most 250 words. Agents running side by side tag facts with their step
   id so a query by step returns only that step.
5. **The main session decides; agents do the bulk.** The main session keeps: decisions and
   their log entries, plans, the verdict on a hand-back, the merge. A fresh agent does the
   sweeps, the findings page, the reading across many files. Frankie asked (2026-11-22): when a
   sub-task gets too complicated, use a Fable 5.2 (`claude-fable-5-2`) subagent rather than an
   Opus one.
6. **Cap every output.** End a command with `| tail -n`, `| head -n`, `--jq` or `cut -c`.
   Mesher logs: the last line only (`| tail -1`); evaluator: its one JSON line.
7. **A step ends clean.** After "state file committed, shmem fact saved", nothing lives only in
   the session. The owner can clear or compact the session at that point, and a new session
   goes on from `STATE.md` alone.

## Environment

- Repository: `/Users/sfli/Research/GrainGrowth` (local git, branch `main`). Start each Bash
  call with `cd /Users/sfli/Research/GrainGrowth`.
- Python through `uv run` (package `ggm` in `python/ggm`). Scratch scripts:
  `uv run python <script>`.
- Mesher build: `cmake -S mesher -B build/mesher && cmake --build build/mesher -j 8`.
  `cmake` is `~/.local/bin/cmake` (`uv tool install cmake`). Dependencies in `deps/`
  (not committed): `cgal-src` (CGAL v6.2.1), `boost_1_86_0` (headers), `eigen` (3.4.0),
  `boost-cmake` (config shim). Homebrew is not writable from this account; do not try
  `brew install`. To rebuild `deps/` from nothing, see `docs/PORT_NOTES.md` section 5.
- Machine: 10 cores, 16 GB. The mesher is single-threaded (no TBB). At most 6 mesher
  processes at once; at most 2 on the full volume (memory).
- Data: `/Users/sfli/Research/CMU/Ni/Anneal0.mic/` (70 layers, `Ni_Anneal0_FullVolume_z<k>.mic`).
  Reference volume: `data/anneal0_4um.npz` (not committed; rebuild with
  `uv run python scripts/voxelize_mic.py /Users/sfli/Research/CMU/Ni/Anneal0.mic data/anneal0_4um.npz`,
  about 15 s).

## The pipeline, one arm on one test bed

```
uv run python scripts/make_inputs.py data/anneal0_4um.npz runs/in/A_even --crop 14:56,80:230,90:240 --keep-every 2 [--sigma 0.006]
./build/mesher/xdm_mesh --input runs/in/A_even.inr --out runs/<step>/<arm>/A_even [options] | tail -1
uv run python scripts/evaluate.py runs/in/A_even runs/<step>/<arm>/A_even
```

`evaluate.py` writes `<mesh>.fidelity.json` and prints one JSON line. A sweep script for a
step lives in `scripts/autoresearch/<step>/` and writes a table `runs/<step>/summary.csv`.
`runs/` is not committed; the step's findings page quotes the numbers and a slim copy of the
summary (under 1 MB) goes to `docs/autoresearch/results/<step>.csv`.

## A step, from plan to commit

1. **Plan:** a section in `PLAN.md` (arms, test beds, prediction, budget), committed. A step
   inside the mandate is approved by a decision entry; a step that changes the metric or the
   test beds needs the owner.
2. **Run:** the main session or an agent (brief = the PLAN section + the rules in point 4 of
   "Keeping the main context small"). Long sweeps run in the background; wait for the
   notification, do not poll.
3. **Check:** recompute one headline number from the stored files. Check the gates (PLAN,
   "The fidelity metric"). A result that breaks a gate is reported, not hidden.
4. **Findings page:** `docs/autoresearch/findings_<step>.md`: the plot or table first with a
   reading line, then what it means in two to five sentences, then the decision.
5. **Close:** `STATE.md` rewritten; finished notes to `STATE_HISTORY.md`; decision logged in
   `DECISIONS.md` (`D-<date>-N<k>`, "yours to overrule"); commit; one shmem fact.

## Limits that only the owner lifts

- The fidelity metric, the test beds and the reference volume are fixed by the owner's
  approval of `PLAN.md`. A change to them is a proposal, not a step.
- No change to the raw data folder. No push to any remote without the owner's word.
- New mesher options are opt-in; the default behaviour of `xdm_mesh` only changes by decision.
- `.claude/` files and `CLAUDE.md` are changed only by the owner.

## Subject rules

- Never tune on the held-out layers of test bed B; B is for confirmation only (PLAN).
- Report the copy-layer baseline next to every held-out BBA.
- Plain words: "boundary-band accuracy (BBA)", "held-out layers", "junction lines" (triple
  and quad lines). Each term defined once per page. Plot before table. No p-values.
