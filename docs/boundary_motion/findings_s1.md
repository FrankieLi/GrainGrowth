# S1 findings: synthesis of phase 2

Branch `feature/boundary-motion-s1`. Every clause of the PLAN.md S1 judging rule is met.
Decisions D-20261130-N88 (paired design, fixed before scoring), N89 (arms taken forward), N90
(default pipeline) and N91 (review corrections to N89 and N90). The paired runs took about 6 minutes on 2 cores, the beds 3 minutes and
the analysis 4 s.

## Recommended pipeline for Anneal0-like data

Anneal0-like means R/h about 7, v dt / h about 1, and 4 um cubic or 4 x 2.3 x 2.3 um voxels.

| step | arm and settings | backing (paired, 95% interval) |
|---|---|---|
| meshing | production mesher, `--init centroid`, sizes x (largest voxel side / 4 um), optimizers off | R1 N57/N70, R2 N72 (no grain lost) |
| face displacement | mesh `lap` smoothing at s = 0.5 h (1 h under label noise), `ray` differencing, mean over all triangles of the face | ties D1 at lag 1 (S1, R2); ahead at lags 2-3 (R2); ahead on flat network faces (S1); better than the counting arms under label noise 0.2 (R2 A6, one level, 3 beds, s chosen under noise; no paired interval against D4 under noise) |
| displacement check | D1 l1local per interval, as a paired cross-check; D1 l1face only on planar faces below 2 voxels per step | S1, R1, D1 N46/N51 |
| face curvature | D3 off, r = 2 h (2 r = 4 h, inside its valid range at R/h about 7) | ahead of D4 on curved network faces, tie with the mesh interior mean (S1). R/h 7 lies between beds: at R/h 5 (sphR20) D3 r 2 h and D4 tie; at R/h >= 8 D4 beats D3 r 2 h on single faces |
| curvature companion | mesh `taubin` jet (2 h read-out) at s = 0 (h 4) / 2 h (h 2), mean over vertices at least 2 h from the face rim | S1, R3 N78 |
| triple lines | mesh-smooth (mesher feature edges, local-linear smoothing over 2 h) | R3 N79/N80 |
| anisotropic voxels | mesh arms only, by elimination: lap ray displacement (tested on 4 x 2.3 x 2.3) and mesh interior curvature (not run on anisotropic voxels) | R2 N75: extra bias +0.002 [-0.013, 0.016] um; D3 and D4 need cubic voxels |

Not carried forward:
- D4 displacement on networks.
- D5 (N86).
- Free-angle wedges.
- Mesh Monge `orig`.
- A5 volume projection.
- Closest-point (`sym`) mesh differencing.

Every number here comes from noise-free synthetic beds unless a label-noise row says otherwise.

## S1 paired runs (fixed in advance: N88, `run_s1_paired.py` docstring)

**Beds.** R2's eight flow beds (sphR20, sphR80, plane_translate, cylinder_shrink, T1 sphere,
tricrystal, Voronoi, driven Voronoi) plus the T1 four grains.

**Sampling.** Cubic h = 4 and 2 um, 4 states (3 on sphR*), placements from seeds 3 and 4 of R2's
random stream. No earlier step used these placements (D1, R1 and R3 used seed indices 3-4 with
their own streams): R2 selected its mesh scales on seed 0 and scored seeds 1-2.

**Arms.** Every setting comes from an earlier step.
- Displacement at lag 1:
  - D1 l1local and l1face.
  - mesh lap ray at R2's s.
  - D4 ind norm 1 h with and without the junction mask.
  - D4 ind corr 1.5 h.
- Curvature:
  - D3 off r 2 h and 3 h.
  - D4 ind corr 1.5 h.
  - mesh taubin jet, whole face and 2 h interior.

**Scoring.** Area-weighted RMS against the whole-face truth. Curvature is relative on curved
single faces (weight 1) and per um elsewhere.

**Statistics.**
- Ranks use the faces every arm covers; the pairwise tests use the faces both arms cover.
- Bootstrap over (bed, seed), then faces, 1000 resamples.
- Tie rule: the interval contains 0, or the gap is under max(1% of the better arm, floor). The
  floor is 1e-3 um, 1e-4 relative and 1e-6 per um.

**Caveat.** Plane and Voronoi regimes have only 2 groups, so their intervals understate
placement scatter; the flat-network and plane verdicts rest on them. The R1 rows at R/h 0-4 in
`s1_regime_curv.csv` use D3 balls outside 2 r <= R (N52) and are not flagged in the CSV.

## Regime table: face displacement

RMS in um. "Paired" means the same faces, seeds and lags. Source files are under
`docs/boundary_motion/results/`.

| regime | h | arms taken forward | evidence | verdict |
|---|---|---|---|---|
| lag 1, all beds (88% network faces) | 4 | mesh ray = D1 l1local | S1: 0.069 vs 0.067, mesh - D1 +0.003 [-0.007, 0.012]; R2 seeds 1-2, D1 - mesh: -0.001 [-0.011, 0.013] | tie |
| lag 1, all beds | 2 | mesh ray = D1 l1local | S1: mesh 0.032 vs D1 0.035, D1 - mesh +0.004 [-0.004, 0.015]; R2: +0.005 [-0.004, 0.017] | tie |
| lag 1, anisotropic 4 x 2.3 x 2.3 | 4 | mesh ray = D1 l1local | R2: D1 - mesh -0.008 [-0.019, 0.004]; D1 planes +0.041 [0.031, 0.054] extra bias | tie (mesh preferred: no plane bias) |
| lags 2-3 (2 to 12 voxels) | 4, 2 | mesh ray | R2: D1 - mesh +0.034 [0.009, 0.063] to +0.132 [0.062, 0.198]; R1: mesh wins from 4 voxels at h 4 and from 1 voxel at h 2 | mesh |
| sub-voxel (abs(d)/h < 0.5) | 4 | D1 l1face | R1: l1face ahead of mesh by 0.007 [0.002, 0.014] (0-0.25) and 0.013 [0.0003, 0.024] (0.25-0.5); best arm per family chosen on the scored data | D1 |
| sub-voxel | 2 | either | R1: ties | tie |
| isolated spheres | 4 | D4 ind corr 1.5 h = mesh = D1 l1local | S1: 0.035 / 0.038 / 0.037, all ties | tie |
| isolated spheres | 2 | D4 corr 1.5 h = D4 norm 1 h = mesh, ahead of D1 l1local | S1: mesh - D1 -0.016 [-0.023, -0.002]; D4 norm - D1 -0.018 [-0.025, -0.007] | mesh or D4 |
| confined (box-axis cylinder, tricrystal) | 4, 2 | all of D1 l1local, mesh, D4 norm 1 h | S1: ties | tie |
| planes | 4 | D4 ind norm 1 h, then D1 l1face | S1: D4 0.0004, l1face 0.0018, mesh 0.0066, l1local 0.0094; D4 - mesh -0.0062 [-0.0087, -0.0032] | D4 |
| planes | 2 | all | S1: ties | tie |
| network, flat faces (Voronoi) | 4 | mesh ray = D4 norm 1 h without junction mask | S1: mesh - D1 -0.020 [-0.028, -0.011]; D4 nojm - mesh -0.0002 [-0.004, 0.004]; for D4 the mask off is better than on here | mesh |
| network, flat faces | 2 | mesh ray = D4 norm 1 h | S1: mesh - D1 -0.022 [-0.028, -0.015] | mesh |
| network, bending faces (driven Voronoi, four grains) | 4 | D1 l1local = mesh ray | S1: 0.081 vs 0.089, +0.008 [-0.004, 0.018]; D4 norm 1 h 0.29 (- mesh +0.21 [0.05, 0.30]); D4 without mask 0.30 | tie; D4 out |
| network, bending faces | 2 | D1 l1local = mesh ray | S1: 0.040 vs 0.045, +0.006 [-0.001, 0.013]; D4 0.19 (+0.15 [0.03, 0.20]); without mask 0.16 | tie; D4 out |
| label noise 0.2 | 4 | mesh ray at s 1 h | R2 A6: mesh 0.148, D4 0.215, D1 l1local 1.21 um (counting arms fail) | mesh (D1 smooth under noise never compared with mesh) |

D4 displacement on networks:
- The junction mask is not the cause. Turning it off ties the masked version at both
  spacings, for example on bending networks at h 2: -0.030 [-0.066, 0.037].
- The driven Voronoi carries most of the error (h 4: 0.32 to 0.36 um against 0.07 to 0.08 for
  D1 and the mesh). The cause is not settled.
- D4's earlier win on networks at h 2 (D4 findings) came from the flat Voronoi only.

## Regime table: face curvature

Relative RMS on curved single faces; per um on network and flat faces.

| regime | h | arms taken forward | evidence | verdict |
|---|---|---|---|---|
| curved single, R/h 4-8 (sphR20 at h 4) | 4 | D3 off r 2 h | S1: 1.5% vs D4 2.9% (tie, [-1.8, 3.1] points) and D3 r 3 h 2.7% (D3 r 2 h ahead, 1.1 [0.6, 1.7] points); R1 H2: D3 beats Monge, 8.8 [5.8, 11.2] points | D3 r 2 h (D4 below its floor) |
| curved single, R/h >= 8 | 4 | D4 ind corr 1.5 h = D3 off r 3 h | S1: D4 0.31% vs D3 r 2 h 1.2%, D4 - D3 r 2 h -0.90 [-1.86, -0.07] points; vs D3 r 3 h -0.62 [-1.20, 0.16] | D4 / D3 r 3 h tie |
| curved single, R/h >= 8 | 2 | D4 ind corr 1.5 h = D3 off r 3 h | S1: D4 0.19%, D3 r 3 h 0.56%, D3 r 2 h 1.1%; D4 - D3 r 2 h -0.93 [-1.56, -0.08]; D4 - D3 r 3 h -0.37 [-0.71, 0.10] | D4 / D3 r 3 h tie |
| same, by shape | 4, 2 | D3 r 3 h on spheres, D4 on tori, tilted and box-axis cylinders | S1 per bed: sphR80 D3 r 3 h 0.13% / 0.08% vs D4 0.42% / 0.14%; cylinder_shrink D4 0.35% / 0.20% vs D3 2.3% / 1.0%; d4_compare (analytic, no intervals): D3 r 3 h wins 5 of 6 spheres, D4 wins tori and tilted cylinders | shape-dependent |
| curved single, mesh | 4, 2 | not carried | S1: mesh interior - D4 +2.5 [1.2, 4.2] (h 4) and +1.5 [0.9, 2.0] points (h 2); R1, R2 likewise | D3/D4 |
| curved network faces (tricrystal, four grains, driven) | 4 | D3 off r 2 h = mesh taubin interior | S1: 1.52e-3 vs 1.37e-3 (mesh - D3 -1.4e-4 [-3.6e-4, 2.9e-4]); D4 1.5h behind D3, +8.7e-4 [0.5e-4, 1.3e-3]; mesh interior beats mesh whole by 7.3e-4 [3.9e-4, 1.3e-3] | tie D3 / mesh interior |
| curved network faces | 2 | D3 off r 2 h = mesh taubin interior | S1: 8.7e-4 vs 7.1e-4 (-1.6e-4 [-3.0e-4, 2.5e-4]); D4 behind D3 +4.4e-4 [2.3e-4, 6.3e-4]; D3 r 3 h behind r 2 h +3.8e-4 [1.2e-4, 5.1e-4] | tie D3 / mesh interior |
| flat network faces (Voronoi) | 4 | D3 off r 2 h | S1: 7.6e-4; r 3 h +1.3e-4 [0.2e-4, 2.6e-4] (coverage 84%); mesh interior +4.2e-4 [1.3e-4, 7.3e-4]; D4 +9.8e-4 [7.1e-4, 1.3e-3] | D3 r 2 h |
| flat network faces | 2 | D3 off r 3 h | S1: 1.9e-4; r 2 h 2.8e-4, r 3 h - r 2 h -9.0e-5 [-1.4e-4, -4.4e-5]; D4 3.3e-4; mesh interior 4.1e-4 | D3 r 3 h |
| planes | 4, 2 | D3 off r 3 h | S1: 4.8e-5 / 7.0e-6 per um, ahead of D4 at both spacings | D3 |

On network faces the curvature floor is mostly coverage. R3 showed that restricting the truth
to what the estimator sees cuts D3's error 1.6 to 3.1 times. None of the junction-aware means
tried in R3 removes it (linear extrapolation changes it by 0-9%; the boundary-only mesh mean is
worse). The mesh's 2 h interior mask is the one variant that helps, and it helps the mesh only.

## Regime table: junctions (R3, paired over placement and state)

Velocity rows on the axis-aligned tricrystal and herring beds are artefacts and are left out.

| case | h | position (um) | velocity (um per interval) |
|---|---|---|---|
| driven Voronoi (curvature flow, 120 degrees) | 4 | mesh-smooth 0.66 = wedge120-mesh 0.74 | mesh-smooth 0.72 = wedge120-mesh 0.76 |
| driven Voronoi | 2 | mesh-smooth 0.35 = wedge120-mesh 0.38 | mesh-smooth 0.39 = wedge120-mesh 0.41 |
| Voronoi (power diagram) | 4 | mesh-smooth 0.77, ahead of vox-smooth by 0.12 [0.11, 0.13] | wedge120-mesh 0.54, marginal (0.010 [0.002, 0.018]) |
| Voronoi | 2 | mesh-smooth 0.40 (by 0.060 [0.056, 0.064]) | wedge120-vox 0.30, marginal |
| four grains (prescribed flow) | 4 | wedge120-vox 0.56 = wedge120-mesh 0.57 | wedge120-vox 0.52 (by 0.026 [0.012, 0.039]) |
| four grains | 2 | wedge120-mesh 0.31, marginal | wedge120-vox 0.28 (by 0.021 [0.014, 0.028]) |
| tricrystal / herring (axis-aligned) | 4, 2 | wedge120 at h 4, mesh-smooth at h 2 (placement-dominated) | artefact |

The default is mesh-smooth:
- It is best or tied on both Voronoi clusters.
- wedge120 carries about 0.16 h of bias when the boundary energies are unequal (herring: 0.63 um
  at h 4, 0.31 um at h 2).
- Its velocity wins come only on prescribed-flow beds (N80).

Quadruple points: wedge120-mesh is lowest on the four grains and the driven cluster (position
1.0 to 1.1 um at h 4, 0.5 to 0.6 um at h 2; driven velocity 1.40 um at h 4), but the four-grain
h 4 results are ties.

## Ties and open items for M1

**Ties left as ties.**
- Displacement at lag 1 between mesh ray and D1 l1local, on every pooled regime at both h and
  on the anisotropic grid. The mesh is preferred for its lag, noise and anisotropy behaviour,
  not for lag-1 accuracy.
- Curvature on curved network faces between D3 off r 2 h and the mesh interior mean.
- Curvature on isolated curved faces with R/h >= 8 between D4 ind corr 1.5 h and D3 off r 3 h.
  Which one is lower depends on the shape.
- Junction position and velocity on the driven cluster between mesh-smooth and wedge120-mesh.

**Open items M1 inherits.**
1. **Junction-aware face means.** The network curvature floor (D3 8.7e-4 to 1.5e-3 per um on
   curved network faces) is a coverage effect. No tested estimator recovers the whole face.
   Report curvature with the face share actually seen.
2. **Label-noise robustness.** Only mesh, D1 and D4 displacement were run under noise (R2 A6).
   D3 and D4 curvature under noise, and D1 smooth against the mesh under noise, were never
   compared. E0 must measure the Anneal0 noise level first.
3. **Anisotropic D3 and D4.** Both refuse non-cubic voxels. On 4 x 2.3 x 2.3 um voxels the
   curvature arm is the mesh interior mean, which trails D3/D4 by 1.5 to 2.5 points on curved
   single faces at cubic spacing.
4. **D4 displacement on bending networks** (3-5x the mesh error on the driven cluster, mask on
   or off). The cause is not traced.
5. **R/h about 7 sits between regimes.** D3 off r 2 h is valid there, but D4's settings are
   ranked on R/h >= 5 beds and the closest S1 bed is sphR20 at h 4 (R/h 5). A bed at R/h 6-8
   with curved network faces would settle the Anneal0 regime directly.
6. **Real data.** Real data adds layer shifts, rigid residuals, missing voxels and vanishing
   faces (T2), none of which were in these beds.

**Selection notes.**
- Every arm and setting in the S1 runs was fixed in N88 before scoring, from earlier steps'
  recommendations, and is scored on seeds 3-4, which no earlier step used.
- The "best" label in `s1_paired_rank.csv` is chosen on the scored data. The prespecified
  pairwise tests in `s1_paired_tests.csv` are the evidence.
- The R1 regime rows pick each family's best arm on the scored data (as R1 says).
- D4's network ranking at h 2 in `d4_compare.csv` and the R2 curvature table were not paired
  across estimators. S1 replaces them where they conflict.
- The per-shape curvature reading (spheres against cylinders) is post hoc.

## Built

| piece | where |
|---|---|
| paired runs (design in the docstring) | `scripts/boundary_motion/s1/run_s1_paired.py` |
| paired ranks, tests, per-bed table, regime tables from committed CSVs | `scripts/boundary_motion/s1/analyse_s1.py` |
| tests (tie rule, paired seeded bootstrap) | `tests/motion/test_s1_analysis.py` |
| results | `results/s1_paired_rank.csv`, `s1_paired_tests.csv`, `s1_paired_bed.csv`, `s1_regime_disp.csv`, `s1_regime_curv.csv`, `s1_regime_junc.csv` (144 kB) |

No shared module was edited. `DECISIONS.md` is touched only by rows N88 to N90.

## Reproduce

Beds (3 minutes), paired runs (h 4 about 1 minute, h 2 about 5 minutes on 2 cores), analysis
(4 s). The analysis reproduces every `s1_*` CSV byte for byte.

```bash
uv run --group dev python -W ignore scripts/boundary_motion/t0/run_bed.py --out runs/t0 \
    --results runs/t0/results
uv run --group dev python -W ignore scripts/boundary_motion/t1/run_t1.py --out runs/t1 \
    --results runs/t1/results
uv run --group dev python -W ignore scripts/boundary_motion/t1v/run_t1v.py --out runs/t1v \
    --only driven --jobs 1 --results runs/t1v/results
uv run --group dev python -W ignore scripts/boundary_motion/s1/run_s1_paired.py --hkeys c4
uv run --group dev python -W ignore scripts/boundary_motion/s1/run_s1_paired.py --hkeys c2
uv run --group dev python -W ignore scripts/boundary_motion/s1/analyse_s1.py
uv run --group dev pytest -q tests/motion/test_s1_analysis.py
```
