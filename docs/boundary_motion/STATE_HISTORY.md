# Boundary motion: state history

Old STATE.md notes, newest first.

## After I0 closed (2026-11-30)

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


## Before I0 closed (2026-11-30)

## Position (2026-11-30)

- Plan v2 approved (D-N8 to D-N20). Phase 0 starting.

## Running

- I0 (infrastructure): implementer subagent in `/Users/sfli/Research/Worktree/gg-bm-i0`,
  branch `feature/boundary-motion-i0`.
- Scribe: creating the Progress page and the Decision log doc.

## Next action

1. Verify I0's hand-back, review it, merge into the track branch.
2. Then T0 and T1 in parallel.

## Waiting on the owner

- CLAUDE.md worktree line (D-N15).

## Moved from STATE.md (2026-12-03)

- D1: swept volume, l1local area best pooled (0.07 um RMS at h 4, 0.035 at h 2); l1face best
  on planes; smoothed indicator the only arm robust to label noise.
- D3: integral-invariant curvature, two-radius off arm 0.04-0.4% of kappa for R/h 10-40
  (valid for 2 r <= R, N52); junction faces floor at 2e-4 to 4e-4 per um.
- v1 plan items folded in (PLAN.md "Carried over", N54).
- R1: D3 beats Monge curvature on every curved bin; closest-point mesh differencing is 4% short
  (D1 beats it at h 4); the post-hoc ray arm ties D1 at h 4 and wins at h 2. Mesher drops small
  enclosed grains with --init image; centroid fallback (N70).
