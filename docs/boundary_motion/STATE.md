# Boundary motion: saved state

Read this first after any restart. Rewrite it, do not append. Keep it under 80 lines.

| what | where |
|---|---|
| why (derivations, the 2021 study, independence) | docs/boundary_motion/ANALYSIS.md |
| plan, claims, metrics, gates, steps | docs/boundary_motion/PLAN.md |
| BM0 inventory and data facts | docs/boundary_motion/findings_bm0.md |
| derivations with figures (source of ANALYSIS) | Claude doc: https://claude.ai/artifact/4pCFG8yNSHpF4Z9gCqDdcD |
| owner's working doc: steps, decisions, questions, answers | Claude doc: https://claude.ai/artifact/QAGM9NGTZ7Q5FmtMaA8QNH (keep in sync with this file) |
| mesh loop (the input to this work) | docs/autoresearch/STATE.md |
| rules for agents | CLAUDE.md |

Branch `boundary-motion-plan`, worktree `.worktrees/boundary-motion-plan`. `main` merged in
(c791a46). `data` and `deps` are symlinks to the main checkout (untracked; do not commit).
Python: the main checkout's `.venv/bin/python`, run from the worktree root.

## Position (2026-11-29)

- BM0 done (`findings_bm0.md`). Only Anneal0 exists on this machine; Anneal1 to Anneal5 must
  come from the owner or the reconstruction thread. BM3 onward is blocked until then.
- Q2 answered for Anneal0 (exterior inside, diameter about 1.0 mm), Q3 answered (no fiducial,
  no end face). Q1 not settled by the data.
- The owner's message of 2026-11-29 approved PLAN with the proposed gates (step 6 of that
  message, left in although marked optional); asked to confirm.
- The eight resume facts were added to shmem from the main checkout's SHMEM_PENDING.md
  (lines 23 to 30); the owner clears them there.

## Next action

1. WAITING FOR THE OWNER: B0 to B2, Q0 (source of Anneal1 to 5), Q1, Q4 to Q6, and the six
   gaps between PLAN and the velocity-estimation doc (R6 joint fit, gate B6, lag analysis,
   per-interval fit, survival term, BM8 rename). Answers arrive in the working doc.
2. BM1 (null pair on Anneal0 and synthetic bed). It needs B1 (faces as the unit) and Q6 (code
   location; `python/ggm/motion/` proposed) for its code.

## Running jobs

None.

## Notes for the next agent

- Never rank a method by a velocity-curvature statistic (PLAN "Metrics").
- Layers 22 to 45 of Anneal0 look reconstructed differently (smaller radius, many more
  low-confidence triangles). Check the cylinder fit per layer block.
