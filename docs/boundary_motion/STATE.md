# Boundary motion: saved state

Read this first after any restart. Rewrite it, do not append. Keep it under 120 lines.
Older notes: STATE_HISTORY.md.

| what | where |
|---|---|
| plan (full) | Claude doc https://claude.ai/artifact/ThTx4T7phbVFEVGKMmSgUR |
| plan sections per step | docs/boundary_motion/PLAN.md |
| decisions | docs/boundary_motion/DECISIONS.md (next free id: D-20261130-N37 (N27-N36 reserved for T0, T1, O1)) |
| derivations, 2021 study | docs/boundary_motion/ANALYSIS.md |
| formats (groundtruth, property model, measured volume) | docs/boundary_motion/groundtruth_format.md |
| findings | findings_bm0.md, findings_i0.md; slim results in results/ |
| artifacts | Progress https://claude.ai/artifact/Be6h5uhCZVyEZDk4nxiuWb, Decision log https://claude.ai/artifact/JqQuG9AMDGK9DqqYQzQf81 |

Track branch `feature/boundary-motion` (local, not pushed), worktree
`/Users/sfli/Research/Worktree/gg-bm` (`data`, `deps` symlinked from the main checkout).
Python: `uv run --group dev ...` from the worktree root; tests `uv run --group dev pytest -q tests`.

## Position (2026-11-30)

- Phase 0 done. I0 merged (5cb21fc): package `python/ggm/motion/` (groundtruth format,
  analytic sphere/plane, property model, virtual experiment, evaluator, D1 reference
  estimator), 25 tests, sphere demo 2.3 s
  (`scripts/boundary_motion/i0/sphere_demo.py --out runs/i0`).
- I0 gate passed as amended (D-N21): naive voxel-face area is 3/2 of the true area, so naive D1
  has a constant +4/3 um bias on the 4 um sphere shrink; Crofton-area D1 RMS 0.037 -> 0.012 um
  from h = 4 to 2 um.
- `.shmem/project` (graingrowth) is committed on the track branch. The main checkout has the
  same file untracked, so a later merge into main must remove that copy first.

## Running

- Nothing.

## Next action

1. T0 (analytic bed) and T1 (front tracker) in parallel, each in its own worktree
   `/Users/sfli/Research/Worktree/gg-bm-<step>` on `feature/boundary-motion-<step>`.
   Write their PLAN.md sections first.
2. Constraints from I0: T1 writes fine labels beside its mesh (the virtual experiment needs
   analytic or fine labels, D-N24); `faces/cls` uses len(classes) for background; the Crofton
   factor is valid only for isotropic normals; D3 uses (pi/8) kappa r^4 since kappa = k1 + k2
   (D-N23).

## Waiting on the owner

- CLAUDE.md worktree line (D-N15).
- Overrule or keep D-N21 (gate amendment) and D-N22 to D-N25.
- Whether to check if the `ggm.orient` cubic-symmetry bug (D-N22) split any Anneal0 grains;
  fixing it changes the reference volume.
