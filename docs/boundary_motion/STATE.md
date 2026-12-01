# Boundary motion: saved state

Read this first after any restart. Rewrite it, do not append. Keep it under 120 lines.
Older notes: STATE_HISTORY.md.

| what | where |
|---|---|
| plan (full) | Claude doc https://claude.ai/artifact/ThTx4T7phbVFEVGKMmSgUR |
| plan sections per step | docs/boundary_motion/PLAN.md |
| decisions | docs/boundary_motion/DECISIONS.md (next free id: D-20261130-N116, N111-N115 reserved for M1) |
| derivations, 2021 study | docs/boundary_motion/ANALYSIS.md |
| formats (groundtruth, property model, measured volume) | docs/boundary_motion/groundtruth_format.md |
| findings | findings_bm0.md, findings_i0.md, findings_t0.md, findings_t1.md, findings_o1.md; slim results in results/ |
| artifacts | Progress https://claude.ai/artifact/Be6h5uhCZVyEZDk4nxiuWb, Decision log https://claude.ai/artifact/JqQuG9AMDGK9DqqYQzQf81 |

Track branch `feature/boundary-motion` (local, not pushed), worktree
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
- D1: swept volume, l1local area best pooled (0.07 um RMS at h 4, 0.035 at h 2); l1face best
  on planes; smoothed indicator the only arm robust to label noise.
- D3: integral-invariant curvature, two-radius off arm 0.04-0.4% of kappa for R/h 10-40
  (valid for 2 r <= R, N52); junction faces floor at 2e-4 to 4e-4 per um.
- v1 plan items folded in (PLAN.md "Carried over", N54).
- Push policy (Frankie 2026-11-30): push the track and every step branch after each merge;
  never main, never force.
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

- Nothing. Subagents return findings text; the loop commits it.

## Next action

1. M1 (mobility recovery, the headline metric), using T2 states with their stated error
   bars, T1v and T1g; then D6. Mesh ray arm needs a length cap first (N103).

## Waiting on the owner

- CLAUDE.md worktree line (D-N15).
- T2 groundtruth error: finer grid in a smaller box, error bars, or level-set fallback (N109).
- N51 accepted by Frankie (N98); N37 revisited as T1g (N99): bed built, face-mean DOF gate
  fails (N102); along-face freedom is real. Frankie to say if more is wanted.
- Q0, Q1, Q4, Q5 from the v1 plan (N54); none needed before P0.
- Overrule or keep any loop decision N21-N37.
