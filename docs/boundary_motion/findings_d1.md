# D1 findings: swept volume per face with area estimators

Date 2026-11-30. Branch `feature/boundary-motion-d1`. Gate: every clause passes except G-bias
for the arm that is best when all beds are pooled (l1local); G-bias passes for the best arm on
planes (l1face) at lag 1. Decisions D-20261130-N43 to N46 and N51 (gate reading, owner to
rule).

![D1 study](results/d1_study.png)

(a) Area-weighted face-displacement RMS against |d|/h, all clean beds pooled, per area arm.
(b) Relative bias per bed at lag 1 (one snapshot interval). (c) RMS under corrupted labels at
h = 4 um, T0 shrinking sphere and T1 Voronoi cluster.

Reproduce (beds about 40 s and 60 s, study about 115 s on 3 cores; 77 tests in 13 s):

```bash
uv run --group dev python -W ignore scripts/boundary_motion/t0/run_bed.py --out runs/t0 \
    --results runs/t0/results
uv run --group dev python -W ignore scripts/boundary_motion/t1/run_t1.py --out runs/t1 \
    --results runs/t1/results
uv run --group dev python -W ignore scripts/boundary_motion/d1/run_d1.py --out runs/d1
uv run --group dev pytest -q tests
```

The study writes `results/d1_summary.csv` (one row per bed, h, lag, arm), `d1_regimes.csv`,
`d1_best.csv`, `d1_corrupt.csv`, `d1_gbias.csv`, `d1_areatime.csv`, `d1_gate.json` and the plot
(`--results` moves them). Two runs give byte-identical CSV and JSON files.

## Gate

| clause | result |
|---|---|
| every arm scored by the I0 evaluator, intervals over faces and seeds | 6 arms x 10 beds x h 4, 2 um; 95% bootstrap over runs (seed, state pair), then faces; T0 16 placements, T1 8 |
| best arm named per regime | below; l1local pooled over all beds at lag 1, both h |
| G-bias, best arm on planes (l1face), lag 1 | pass on plane_slow, plane_translate, plane_static at h 4 and 2 (abs z at most 1.8) |
| G-bias, best pooled arm (l1local), lag 1 | zero-motion pass (trivial on clean labels, see below); planes fail, bias -0.27% (h 4) to +0.15% (h 2), abs z 3.8 to 14 |
| whole study under 30 minutes | about 2 minutes |

## What the area arms measure

Net swept volume is unbiased under random placement, so the bias of d is the bias of the area.
Area ratios on the static T0 shapes (3 placements, before any flow was scored; D-N44):

| arm | idea | plane | sphere | cylinder | torus | saddle |
|---|---|---|---|---|---|---|
| naive | voxel faces = integral of the L1 norm of n | 1.630 | 1.501 | 1.273 | 1.495 | 1.443 |
| crofton | naive / 1.5 | 1.087 | 1.001 | 0.849 | 0.997 | 0.962 |
| l1face | naive / L1 norm of the face's SVD plane normal | 1.000 | 1.244 | 1.005 | 0.993 | 1.421 |
| l1local | each voxel face / L1 norm of its smoothed-indicator normal | 0.993 | 0.995 | 0.993 | 0.993 | 0.995 |
| intercept13 | 13-direction line intercepts, solid-angle weights | 1.003 | 1.000 | 0.980 | 1.001 | 1.005 |
| smooth | pairwise TV of Gaussian-smoothed indicators | 0.997 | 1.000 | 1.003 | 0.992 | 0.999 |

(h = 2 um; l1local at its 1.5-voxel width, smooth at 1 voxel. The plane ratio mixes in the
clipping of the shifted window; displacements do not depend on it.) The axis-plane deficit
of intercept13 (-7.3%) is intrinsic to 13 directions (D-N43); smooth loses area where the
curvature radius nears 3 sigma (torus tube 16 um at h 4: 0.958).

## Best arm per regime

From `results/d1_best.csv`: lowest area-weighted RMS per (h, class, |d|/h bin); arms whose
interval overlaps the best are tied. Classes: isotropic (both spheres), confined normals (both
cylinders, tricrystal), plane (plane_slow, plane_translate), network (four grains, Voronoi).

| class | h 4 um, abs(d)/h 0.25 to 2 | h 2 um, abs(d)/h 0.25 to 2 | not distinguishable from best |
|---|---|---|---|
| isotropic | intercept13, crofton (0.036 to 0.037 um) | smooth (0.007 um) | crofton, intercept13, l1local, smooth |
| confined | l1local (0.054 to 0.16 um) | smooth (0.029 um) | l1local, smooth (intercept13 at h 4) |
| plane | l1face (0.0015 to 0.010 um) | l1face (0.0026 to 0.0048 um) | l1local and intercept13 tie at abs(d)/h 1 to 2 |
| network | l1face (0.056 to 0.17 um) | l1local, l1face (0.028 to 0.070 um) | intercept13, l1local, l1face |
| all, pooled | l1local (0.071 um at 0.5 to 1) | l1face/l1local (0.035 um at 0.5 to 1) | intercept13 |
| noisy labels | smooth | (not run at h 2) | none: every count arm is 3 to 20 times worse |
| missing voxels | intercept13 | (not run at h 2) | l1face, l1local on networks |

l1local is the only arm within its interval of the best in every clean class; l1face fails on
curved single faces (sphere +0.71 um, cylinder +0.23 um bias at h 4); crofton fails wherever
normals are not isotropic (cylinder -18%, tricrystal -23%, plane -8%).

## Per bed, lag 1

From `results/d1_summary.csv` (bias / RMS in um, 95% intervals in the CSV):

| bed | abs(d)/h at h 4 | l1face h 4 | l1local h 4 | intercept13 h 4 | smooth h 4 | l1local h 2 | best h 2 |
|---|---|---|---|---|---|---|---|
| sphere_shrink | 1.18 | +0.713 / 0.917 | -0.028 / 0.068 | -0.012 / 0.061 | -0.082 / 0.115 | -0.028 / 0.031 | intercept13 0.012 |
| cylinder_shrink | 1.22 | +0.230 / 0.654 | -0.023 / 0.194 | -0.115 / 0.223 | -0.047 / 0.192 | -0.032 / 0.068 | smooth 0.056 |
| plane_translate | 1.00 | -0.003 / 0.011 | -0.011 / 0.015 | -0.014 / 0.017 | +0.030 / 0.032 | +0.006 / 0.009 | l1face 0.006 |
| plane_slow | 0.25 | -0.000 / 0.002 | -0.002 / 0.003 | -0.003 / 0.003 | +0.008 / 0.008 | +0.001 / 0.003 | l1face 0.003 |
| T1 sphere | 1.15 | +0.862 / 1.070 | -0.030 / 0.037 | -0.005 / 0.023 | -0.009 / 0.024 | -0.028 / 0.029 | crofton 0.006 |
| T1 cylinder | 1.10 | -0.254 / 0.672 | +0.000 / 0.165 | +0.078 / 0.185 | +0.000 / 0.167 | +0.009 / 0.066 | l1local 0.066 |
| T1 tricrystal | 0.64 | -0.044 / 0.060 | -0.023 / 0.032 | -0.050 / 0.065 | -0.046 / 0.070 | -0.018 / 0.023 | smooth 0.021 |
| T1 four grains | 0.18 | +0.010 / 0.056 | +0.012 / 0.057 | +0.006 / 0.060 | +0.011 / 0.065 | +0.008 / 0.030 | l1face 0.027 |
| T1 Voronoi | 0.35 | -0.006 / 0.048 | -0.008 / 0.052 | -0.015 / 0.055 | -0.024 / 0.124 | -0.007 / 0.034 | l1face 0.030 |
| plane_static | 0 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | all exact |

- **Error against v dt / h.** RMS grows with |d|/h in every arm (plot a), roughly as
  |d| times the arm's relative area error once |d| exceeds about h/2; below that the
  digitisation noise of net volume dominates (sub-voxel four-grain case: 0.06 um at h 4,
  0.03 um at h 2, every arm tied). Halving h halves the l1local RMS on networks and cylinders
  and cuts it threefold on planes, but leaves its -0.6% sphere bias (normal noise, D-N44).
- **Relative errors at v dt near one voxel (h 4).** l1local: 0.4% (plane) to 3.8%
  (cylinders) relative RMS; networks 3.1% (Voronoi) and 6.5% (four grains, whose |d| is
  0.7 um). These are the numbers R1's mesh differencing has to beat (D-N38).

## Corrupted labels (h 4 um, lag 1, 8 seeds)

From `results/d1_corrupt.csv`, bias / RMS in um (clean row for comparison):

| bed | corruption | crofton | l1face | l1local | intercept13 | smooth | gross excess (um) |
|---|---|---|---|---|---|---|---|
| sphere_shrink | none | -0.007 / 0.064 | +0.713 / 0.917 | -0.028 / 0.068 | -0.012 / 0.061 | -0.082 / 0.115 | 0 |
| sphere_shrink | noise 0.05 | +0.540 / 0.559 | +0.632 / 0.732 | +0.548 / 0.569 | +0.340 / 0.359 | -0.067 / 0.111 | 0.009 |
| sphere_shrink | noise 0.2 | +1.537 / 1.561 | +1.678 / 1.716 | +1.575 / 1.601 | +1.084 / 1.103 | -0.059 / 0.129 | 0.146 |
| sphere_shrink | missing 0.05 | -0.155 / 0.198 | +0.122 / 0.466 | -0.180 / 0.217 | -0.082 / 0.135 | +0.049 / 0.120 | 0 |
| sphere_shrink | missing 0.2 | -0.693 / 0.827 | -0.900 / 1.045 | -0.723 / 0.851 | -0.321 / 0.486 | +0.652 / 0.676 | 0 |
| plane_translate | noise 0.05 | -0.652 / 0.653 | -0.359 / 0.361 | -0.370 / 0.372 | -0.296 / 0.298 | +0.014 / 0.036 | 0.013 |
| plane_translate | noise 0.2 | -1.349 / 1.350 | -1.117 / 1.118 | -1.132 / 1.133 | -0.912 / 0.914 | -0.005 / 0.060 | 0.198 |
| plane_translate | missing 0.05 | -0.249 / 0.250 | +0.079 / 0.082 | +0.070 / 0.074 | -0.005 / 0.022 | -0.123 / 0.125 | 0 |
| T1 Voronoi | noise 0.05 | +0.027 / 0.192 | +0.064 / 0.221 | +0.060 / 0.213 | +0.024 / 0.135 | -0.022 / 0.139 | 0.357 |
| T1 Voronoi | noise 0.2 | +0.152 / 0.554 | +0.175 / 0.582 | +0.171 / 0.577 | +0.106 / 0.397 | -0.020 / 0.173 | 1.284 |
| T1 Voronoi | missing 0.2 | -0.060 / 0.187 | -0.013 / 0.121 | -0.018 / 0.121 | +0.007 / 0.125 | +0.103 / 0.380 | 0 |
| plane_static | noise 0.05 | -0.005 / 0.034 | -0.006 / 0.037 | -0.006 / 0.036 | -0.006 / 0.037 | -0.006 / 0.040 | 0.577 |
| plane_static | noise 0.2 | +0.006 / 0.054 | +0.007 / 0.059 | +0.007 / 0.059 | +0.007 / 0.063 | +0.009 / 0.081 | 1.964 |

- **Label noise biases every counting arm the same way:** flipped boundary voxels roughen
  the surface, the counts grow, |d| shrinks (sphere and plane biases toward zero motion, 9%
  of d at 5% noise). Net volume stays unbiased: on the zero-motion bed every arm keeps a zero
  mean within its interval (noise floor 0.018 um at 5%, 0.031 um at 20%). The smooth arm
  averages the roughness away and keeps its clean bias (sphere -0.06 um, plane under 0.015 um,
  Voronoi -0.02 um) up to 20% noise.
- **Gross swept volume has a positive floor:** gross minus |net| per true area is 0.58 um on
  the static plane at 5% noise and 1.96 um at 20%, larger than the motion itself in the
  sub-voxel regime; net, not gross, is the estimator.
- **Missing boundary voxels** remove volume and area together; intercept13 (diagonal lines
  bridge the holes) stays within 0.01 to 0.08 um of bias on all three beds at 5%; smooth fails
  at 20% because holes become surface (P_i + P_j - P_ij counts them only partly).

## G-bias and the interval area

From `results/d1_gbias.csv` (mean of per-seed area-weighted signed errors, SE over seeds):

| bed | h | true d (um) | l1face mean (um) | SE | pass | l1local mean (um) | SE | pass |
|---|---|---|---|---|---|---|---|---|
| plane_slow | 4 | 1 | -0.00013 | 0.00019 | yes | -0.0024 | 0.00017 | no |
| plane_slow | 2 | 1 | +0.00022 | 0.00036 | yes | +0.0013 | 0.00034 | no |
| plane_translate | 4 | 4 | -0.0028 | 0.0016 | yes | -0.0106 | 0.0014 | no |
| plane_translate | 2 | 4 | +0.0008 | 0.0006 | yes | +0.0059 | 0.0006 | no |
| plane_static | 4, 2 | 0 | 0 | 0 | yes | 0 | 0 | yes |

The clean zero-motion pass is exact by construction (the static plane is labelled identically
in both states); the real zero-motion test is the corrupted static plane, where every arm keeps
a zero mean within its interval. At lag 4, l1face also fails once on plane_slow at h 2
(z = 2.14; `gbias_plane_best_arm_all_lags_pass` is false in `d1_gate.json`), most likely the
same interval-area effect plus multiple testing over lags. The plane-best arm is chosen and
tested on the same data; its z-values are small, so this selection effect is minor.

The test is sharp: the SE of a plane is 0.005% to 0.04% of d, so l1local's 0.1% to 0.3%
normal-noise bias fails it although it is the best arm on curved and network beds. At lag 3 to
4 on plane_translate every arm fails with a positive bias that grows as lag squared: the clipped
plane's area changes non-linearly as it crosses the box, and the two-snapshot interval area
misses it. `results/d1_areatime.csv` predicts 0.014, 0.051 and 0.116 um at lag 2, 3, 4 from the
truth areas alone; l1face measures 0.012, 0.047 and 0.113 um at h 2 (D-N46). Faces that change
area non-linearly within one interval carry this bias in D1 whatever the area arm.

## Built

| piece | where |
|---|---|
| net and gross swept volume, six area arms, wall end-segment weight, interval area | `python/ggm/motion/direct_d1.py` |
| study: beds, placements, lags, corruptions, regimes, G-bias, plot | `scripts/boundary_motion/d1/run_d1.py` |
| tests (8) | `tests/motion/test_direct_d1.py` |

No shared module was changed; `estimators.py` stays the I0 reference.

## Open items for R1

- Error against R/h is not analysed per shape (the plan asks for R/h and v dt / h); only two
  spacings per shape enter. R1 or R2 should add the R/h axis.
- Intervals in `d1_summary.csv` come from the evaluator bootstrap, which treats each
  (seed, state pair) as independent although pairs within a seed share the placement and
  lags of 2 or more overlap, so they are slightly narrow; `d1_best.csv` resamples by
  (bed, seed) and is the one to trust for ties.

- Head-to-head with mesh differencing (D-N38) on the same beds, seeds and lags: use
  `d1_direct(..., arms=("l1local", "l1face", "smooth"))`; at |d|/h near 1 the D1 bar is
  0.07 um (h 4) and 0.035 um (h 2) pooled RMS, 0.05 um on the Voronoi cluster at h 4.
- A hybrid arm (l1face where the face is planar by its own SVD residual, else l1local) would
  take the best of both; not built here.
- With noisy labels the area should come from the smooth arm even when the count arms win on
  clean data; R1 should compare under 5% noise, where every count arm loses 9% of d.
- Interval-area bias on faces whose area changes non-linearly (clipped faces, vanishing
  faces) is a D1 property to weigh against mesh differencing, which sees the swept surface.
- Independent-speed curved faces (T1v) and anisotropic voxels (2.3 x 2.3 x 4 um) were not
  scored; `volume_areas` supports anisotropic spacing but no test covers it.
