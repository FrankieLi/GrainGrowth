# Boundary motion: saved state

Read this first after any restart. Rewrite it, do not append. Keep it under 120 lines.
Older notes: STATE_HISTORY.md.

| what | where |
|---|---|
| plan (full) | Claude doc https://claude.ai/artifact/ThTx4T7phbVFEVGKMmSgUR |
| plan sections per step | docs/boundary_motion/PLAN.md |
| decisions | docs/boundary_motion/DECISIONS.md (next free id: D-20261130-N171) |
| derivations, 2021 study | docs/boundary_motion/ANALYSIS.md |
| formats (groundtruth, property model, measured volume) | docs/boundary_motion/groundtruth_format.md |
| findings | findings_bm0.md, findings_i0.md, findings_t0.md, findings_t1.md, findings_o1.md; slim results in results/ |
| artifacts | Progress https://claude.ai/artifact/Be6h5uhCZVyEZDk4nxiuWb, Decision log https://claude.ai/artifact/JqQuG9AMDGK9DqqYQzQf81 |

Track branch `feature/boundary-motion` (pushed after each merge), worktree
`/Users/sfli/Research/Worktree/gg-bm` (`data`, `deps` symlinked from the main checkout).
Python: `uv run --group dev ...` from the worktree root; tests `uv run --group dev pytest -q tests`.

## Position (2026-11-30, 09:00 UTC)

- Merged and pushed: I0, T0, T1, O1, T1v, D1, D3, D4, R1, R3, R2, D5 (negative, N86), S1, R4.
- R4: R5 registration (lattice rotation, exterior axis, axial least squares) is the default;
  G-reg restated by Frankie for now (N97), what was tried listed in findings_r4.md.
- Phase 2 closed by S1: default pipeline = production mesher (--init centroid) + mesh lap ray
  displacement (s 0.5 h), D1 l1local cross-check, D3 off r 2 h curvature (mesh interior
  companion), mesh-smooth triple lines; anisotropic voxels: mesh arms only (N89-N91).
- R2: curvature wants about 3x the position smoothing scale (3.06 [3.02, 3.12]); exponents
  differ from the error model; mesh ray ties D1 at lag 1, wins at lags 2-3; anisotropic
  4x2.3x2.3 um adds under 0.02 um displacement bias; label noise doubles the displacement s.
- R3: mesh-smooth (local-linear fit of mesher feature edges) best for triple-line position on
  networks; the 120-degree wedge is biased about 0.16 h where energies differ; the D3/D4 network
  curvature floor is mostly coverage (interior vs whole face), not removed by extrapolation.
- R1: D3 beats Monge curvature on every curved bin; closest-point mesh differencing is 4% short
  (D1 beats it at h 4); the post-hoc ray arm ties D1 at h 4 and wins at h 2. Mesher drops small
  enclosed grains with --init image; centroid fallback (N70).
- D4: level-set curvature 0.18% for R/h >= 5 (best on tori and tilted cylinders; D3 at 3 h
  wins on spheres); displacement best at h 2 except sub-voxel networks.
- T1v: tracker verified (closed forms 2.9e-4, angles 0.9 deg, MacPherson-Srolovitz 0.13%,
  first order in time and mesh); driven Voronoi cluster (independent speeds) runs clean.
- Push policy (Frankie 2026-11-30): push the track and every step branch after each merge;
  never main, never force.
- E0b (merged, stopped at step 1, N165-N168): same-composition hold-out A2 (pair seed 71);
  pooled k^ and y_piece maps passed, two per-class k^ cells failed (twin >=256 0.846; low angle
  upper bound 1.34), at the judge's resolution limit. No real data read. E0 closed (option c).
  Runs in runs/e0b.
- E0 (merged, stopped at step 1, N159-N162): no real data read. Odd/even split validated on T3a:
  y_piece map transfers A->B (1.03-1.13, marginal at >=256 h^2); k^ map fails at >=256 (1.18),
  from A's large twin faces whose error is common to both halves (invisible to any half null).
  Step 0 was committed after an A-only pilot and after A's measurement began (disclosed). Runs
  in runs/e0.
- X1 (merged, N153-N156): T3b's absolute gap = row selection ~0, truth definition 4-7%
  (time averaging: interval truth vs read-back; read-back also population-dependent), curvature
  model 2-10% (part leftover noise, part scale). Post hoc choice: P0 absolute reference is
  matched-row interval truth with read-back and assigned beside it. Bias bar per tier: T3b
  (2 um, wall) -5.2% (sd 1.8, per class to -7.4%), primary; T2/H1 -0.2%. Runs in runs/x1.
- T3b (merged, not passed as written, N147-N151): pipeline made runnable at full volume
  (D1 boxes, face-by-face smoothing, bit-identical; peaks 2.5-3.3 GB); scored blind on T3a
  states 1-5. Class ratios hold (A +0.3 / -0.2%, B -1.3 / -3.5%, C null -2.3 / -2.8%); absolutes
  8-12% below the read-back truth-fit (fails the bands), 5-7% below matched-row truth. Review
  decomposition: rows ~0 +- 2%, truth definition 4-6%, curvature model 3-7%. N146 had moved the
  bands to the read-back reference (loop's error). D6 median +1-2%. Runs in runs/t3b.
- T3a (merged, built and run, not passed as written, N141-N145): Anneal0-seeded threshold
  dynamics on the full volume at 2 um inside a fitted cylinder wall (neutral wetting), 2,294
  grains; runs A (measured orientations; twin faces 12.3% by count, 21.9% by area), B (permuted,
  seed 51; 2.0%), C (equal M gamma), 6 states each, 9-12 min per run. Misses: low-angle slope
  1.11-1.13 over assigned, Herring end bins 2.2-2.6 deg, contact at state 0 (C also 1), memory
  8.15-8.56 GB decimal. 2 um vs 1 um truth: displacement 17-21%, curvature 18%, +8-10% fast.
  Tolerances not committed before runs (review). Frozen pipeline needs ~136 GB at full volume.
  Runs in runs/t3a.
- H1 (merged, not passed, N135-N139): new T2 seed 41; physics clauses met; M1c absolute
  -1.2 / -1.2 / -1.6%, low-angle ratio +4.3%, twin ratio +7.2% (old -16%). Bands now (N139):
  absolute +-10%, twin ratio +-20% with no low bias, low-angle ratio +-10% (floor), no survival
  term. They are the spread of two point estimates; interval union about +-12 to 13% / +-24% /
  +-12%; realization variance exceeds the bootstrap; twin error unresolved and depends on class
  composition. D6: median only, error over assigned mobility (relative RMS ill-defined where
  truth k <= 0). D1 state-4 anomaly is one face (wrap or matching). Runs in runs/h1.
- D6 (merged, not passed, N129-N134): grain-level MS per-grain median consistent (+0.3 to
  +12% across rules and truth operators), RMS not established (D is 2-8% of 2 pi L on T2);
  class split unidentified (composition regression, MS misspecified on anisotropic T2). Kept as
  a whole-grain rate cross-check. Runs in runs/d6.
- M1c (merged, not passed, N123-N127): piece-rule fix gives T2 displacement slope 1.003; rim
  de-attenuation fit -6 / +2 / +8% vs matched truth, twin ratio -16% (model); survival fails
  with bracketed timing. Design and scored placements share faces (review). M1 closed (N128):
  bias bands absolute +-10%, twin ratio low ~15%, no survival term. Runs in runs/m1c.
- M1b (merged, not passed, N117-N121): rim-identity face curvature gives 99.96% coverage on
  T2 at scale 0.94-1.01; blind design held; (a) twin -11%, (b) +16-26% from the mixture-EIV
  likelihood (review); piece rule has a single-piece gap; survival term needs bracketed timing.
- M1 (merged, not passed as pre-registered, N113-N115): on T2 in-regime faces (12%; general
  5%) class ratios 0.455 / 0.653 vs 0.45 / 0.60; absolute values inherit D3's low scale
  (0.77-0.86 of true curvature) and read +11-21% vs matched truth; the 3 h mesh ray cap
  truncates fast faces; survival term and held-out law checks fail. Faces stay the unit.
  Outputs in runs/m1 (not committed).
- T2 (merged, finished at Frankie's request N104; G-sim not passed as pre-registered, N109):
  threshold dynamics at 256^3, 1 um; physics checks pass (MacPherson-Srolovitz, angles,
  growth law, class mobility contrast to 1%). The 1 um truth carries 14-31% of the interval
  displacement, 29-34% velocity, 19%+ curvature vs 0.5 um, partly a systematic fast bias.
  Mobility contrast capped at 4. Run outputs in this worktree's runs/t2 (not committed).
- T1g (merged): periodic GBPD bed, 24 grains, 144 faces, exact labels, v_n, kappa, junctions.
  Exactness gates pass; the face-mean DOF gate fails unit-free (0.20-0.28 vs 0.98, N102). Use
  it for displacement truth and along-face speed variation (std 0.43 of RMS speed), not
  curvature (R/h 130). Mesh ray arm needs a length cap (N103).

## Running

- Nothing; loop paused at P0 for Frankie. Subagents return findings text; the loop commits it.

## Next action

1. Waiting on Frankie (N170): sign P0 (docs/boundary_motion/P0_preregistration.md), Q0
   (Anneal1-5 files), and include or not the optional widen-only real null read.
2. After signature: compute the bars (P0 section 8), freeze the commit, then E1.
   Seeds used: 11-13, 21-23, 31-33, 41-43, 51, 52, 61, 71.

## Waiting on the owner

- CLAUDE.md worktree line (D-N15).
- T2 groundtruth error: finer grid in a smaller box, error bars, or level-set fallback (N109).
- N51 accepted by Frankie (N98); N37 revisited as T1g (N99): bed built, face-mean DOF gate
  fails (N102); along-face freedom is real. Frankie to say if more is wanted.
- Q0, Q1, Q4, Q5 from the v1 plan (N54); none needed before P0.
- Overrule or keep any loop decision N21-N37.
- Frankie (2026-12-03): the loop makes the decisions for this thread and logs each one.
