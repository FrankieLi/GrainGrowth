# R2 findings: smoothing scale against the assumption sets

Branch `feature/boundary-motion-r2`. Every clause of the PLAN.md R2 judging rule is met.

- **Hypothesis H ("two optimal scales") is confirmed as a ratio.** Curvature's optimal smoothing
  scale is about 3 times position's in every cell.
- **H is refuted as the predicted exponents.** The measured laws are not h^(2/3) kappa^(-1/3) and
  h^(2/5) kappa^(-3/5).
- **Mesh displacement.** Measured along the smoothed normal (`ray`) on meshes smoothed by
  0.5 to 1.4 h, it ties D1 l1local at one interval (lag 1) at every spacing and beats it at
  lags 2 and 3 on held-out seeds, so it wins pooled over lags 1 to 3. The pairs are 88% network
  faces.
- **Face-mean curvature.** It wants little smoothing, and the mesh still loses to D3 and D4 there.
- **Anisotropic voxels.** The 4 x 2.3 x 2.3 um voxels add almost no bias.

Decisions D-20261130-N72 to N75 and N85 (review fixes). `recon_r1.py` is unchanged.

![R2 static spheres](results/r2_static.png)

**Static spheres (`r2_static.png`), Laplacian (`lap`) arm.**
- **Panel (a)** shows vertex position RMS against the smoothing scale s; panel (b) shows the
  vertex kappa relative RMS. Each covers R 10, 20, 40, 80 um at h 4 (solid) and h 2 (dashed);
  stars mark s*.
- **Panel (c)** plots the measured s* against the predicted law h^b kappa^c. Position is red,
  curvature blue; open markers are cells whose minimum sits at the edge of the s grid.

![R2 flow beds](results/r2_flow.png)

**Flow beds (`r2_flow.png`).** Seeds 1 and 2 are scored at settings chosen on seed 0.
- **Panel (a)** shows face displacement RMS against |d|/h over all 8 beds.
- **Panel (b)** shows face kappa relative RMS against R/h on curved single faces.
- Solid lines are h 4, dashed h 2.

## Gate

| clause | result |
|---|---|
| error maps over R/h and v dt / h for each arm | static: s, h (2, 2.83, 4 and anisotropic) and R/h 2.5 to 40 (`r2_static_curves.csv`, `r2_sstar.csv`); flow: 6 abs(d)/h bins and R/h bins per spacing (`r2_flow_maps.csv`); per bed and lag (`r2_flow_disp.csv`, `r2_flow_curv.csv`) |
| Pareto front, surface error against curvature error | `r2_pareto.csv` per (h, R): every front point is a `taubin` setting (67 of 67); `lap` and `jet` are dominated |
| measured optimal s for position and for curvature, with intervals, compared with the predicted exponents; H settled | `r2_sstar.csv`, `r2_exponents.csv`, `r2_twoscales.csv`: H confirmed as two scales (ratio 3.06 [3.01, 3.14]); predicted exponents refuted for position; for curvature, after adding the read-out ball (post hoc), the h exponent matches and the kappa exponent does not |
| anisotropic extra bias measured | `r2_aniso.csv` (static), `r2_flow_aniso.csv` (flows): extra displacement bias +0.002 [-0.013, 0.016] um (mesh ray) |
| under 2 hours, no run over 30 minutes | about 63 min on 3 cores in all (pilots and one discarded flow pass included). Final runs: static 10.8 min; flows 13.1 min (c4, a4) and 15.4 min (c2) |

## Design (D-N72)

**Static spheres.**
- Grain 1 inside grain 2, R = 10, 14, 20, 28, 40, 56, 80 um. The box is 2 R + 24 um, rounded up to
  8 um. Each of 4 seeds places the centre at a random sub-voxel offset.
- Spacings: cubic h = 2, 2.83, 4 um, and anisotropic (dz, dy, dx) = (4, 2.3, 2.3) um.
- Label noise: p = 0 everywhere, plus 0.1 and 0.3 at h 2 and 4. In all, 224 runs.

**Flow beds.**
- Beds: sphR20, sphR80, plane_translate, cylinder_shrink, T1 sphere, tricrystal, Voronoi and T1v
  driven Voronoi.
- The first 4 states (3 on sphR*), lags 1 to 3.
- Spacings: c4, c2 and a4 (anisotropic), 3 seeds each, plus label noise 0.2 at c4 on sphR20,
  plane_translate and Voronoi. In all, 81 tasks.
- Each mesh family's s is selected on seed 0 and scored on seeds 1 and 2.

**Mesher.**
- Production sizes are scaled by the largest voxel side / 4 um.
- Every state uses `--init centroid` (R1 open item: one seeding for all states). No run lost a
  grain. `--init image` drops the R 10 um sphere at h 2 and 4.
- Centroid meshes are not uniform: 0.9 to 3 um edges at h 4.

**Arms** (`recon_r2.py`). Each face is split onto its own vertices (no averaging across junction
lines), then smoothed with an explicit physical scale s, on the grid s/h = 0, 0.35, ..., 8:
- `lap`: Gaussian heat-kernel smoothing, with bias about kappa s^2. This is the error model's
  operator.
- `taubin`: lambda = 1, mu = -1 on the same kernel, x' = 2 G x - G G x, with bias about s^4.
- `lap-pin` (A3): vertices on junctions and walls are held fixed.
- `jet`: Monge fit on the raw mesh within r = 2 s, bounded to the face (R1 open item).

**Read-outs.**
- Position: distance of a vertex to the exact sphere.
- Curvature: degree-2 jet within 2 h on the smoothed mesh (widened to 16 points).
- Displacement: R1's `sym` and `ray` between smoothed meshes. Tuning the `ray` smoothing scale
  was an R1 open item; here s does that.
- A5: least-squares projection onto grain volume changes from voxel counts, using unsmoothed face
  areas.
- A4: least-squares per-interval displacement from all pairs in states 0 to 3.

## Two optimal scales (`r2_sstar.csv`, `r2_exponents.csv`, `r2_twoscales.csv`)

s* is the minimum of the pooled vertex RMS curve (parabola in log s). Intervals are 95%, from 400
bootstraps over (seed, octant of the sphere).

**Optimal scales and the errors at them.** "raw -> s*" is the RMS on the unsmoothed mesh, then
at s*; position RMS is in um, curvature RMS relative. * marks a minimum at the grid edge.

| arm | h | R | s*_x (um) | position RMS raw -> s* | s*_kappa (um) | curvature RMS raw -> s* |
|---|---|---|---|---|---|---|
| lap | 2 | 10 | 1.1 [0.94, 1.25] | 0.345 -> 0.276 | 2.82 [2.67, 2.96] | 0.647 -> 0.150 |
| lap | 2 | 20 | 1.63 [1.50, 1.73] | 0.338 -> 0.239 | 5.05 [4.64, 5.38] | 1.25 -> 0.093 |
| lap | 2 | 40 | 2.28 [2.23, 2.33] | 0.357 -> 0.172 | 8.12 [7.97, 8.28] | 1.96 -> 0.065 |
| lap | 2 | 80 | 2.95 [2.93, 2.98] | 0.377 -> 0.139 | 12.5 [12.3, 12.6] | 3.10 -> 0.049 |
| lap | 4 | 10 | 1.4* | 0.762 -> 0.729 | 2.59 [2.42, 2.75] | 0.307 -> 0.224 |
| lap | 4 | 20 | 2.02 [1.86, 2.29] | 0.736 -> 0.616 | 5.76 [5.45, 6.04] | 0.665 -> 0.141 |
| lap | 4 | 40 | 3.37 [3.12, 3.49] | 0.704 -> 0.446 | 10.3 [9.66, 10.8] | 1.34 -> 0.103 |
| lap | 4 | 80 | 4.49 [4.35, 4.63] | 0.698 -> 0.350 | 16.3 [16.0, 16.6] | 1.83 -> 0.062 |
| taubin | 2 | 20 | 4.68 [4.40, 4.85] | 0.338 -> 0.126 | 7.71 [7.24, 8.12] | 1.25 -> 0.066 |
| taubin | 2 | 80 | 10.6 [10.5, 10.7] | 0.377 -> 0.046 | 16* | 3.10 -> 0.044 |
| taubin | 4 | 20 | 5.04 [4.74, 5.35] | 0.736 -> 0.426 | 8.75 [8.09, 9.47] | 0.665 -> 0.100 |
| taubin | 4 | 80 | 14.2 [14.0, 14.5] | 0.698 -> 0.143 | 26.2 [25.4, 32] | 1.83 -> 0.048 |

**Fitted laws.** log s* = a + b log h + c log abs(kappa) over cubic, noise-free cells with an
interior minimum (kappa = 2/R). Intervals come from the bootstrap replicates.

| arm | quantity | cells (at edge) | b (h) | c (kappa) | predicted b, c | predicted inside both intervals |
|---|---|---|---|---|---|---|
| lap | position | 20 (1) | 0.49 [0.40, 0.55] | -0.51 [-0.56, -0.49] | 0.67, -0.33 | no |
| lap | curvature | 21 (0) | 0.19 [0.15, 0.23] | -0.79 [-0.80, -0.77] | 0.40, -0.60 | no |
| lap | curvature, s_eff = sqrt(s*^2 + h^2) (post hoc) | 21 (0) | 0.38 [0.36, 0.41] | -0.63 [-0.63, -0.62] | 0.40, -0.60 | b yes, c no |
| taubin | position | 21 (0) | 0.30 [0.26, 0.34] | -0.70 [-0.72, -0.68] | | |
| taubin | curvature | 18 (3) | 0.12 [0.02, 0.17] | -0.85 [-0.90, -0.84] | | |
| jet | curvature | 12 (9) | 0.38 [0.31, 0.49] | -0.65 [-0.74, -0.58] | 0.40, -0.60 | yes |

**The ratio of the two scales.** For `lap`, s*_kappa / s*_x pools (geometric mean over interior
cells, every noise-free spacing including anisotropic) to 3.06 [3.02, 3.12] (position and
curvature resampled with shared bootstrap weights). Every one of the 28
cells has its lower bound above 1. Per cell it runs from 1.46 (R 10 um at a4, edge) to 4.22
(R 80 um at h 2), and it grows with R/h. For `taubin` the pooled ratio is 1.71 [1.69, 1.75].

**Reading H.**
- Two scales are needed: position at about 0.5 to 1.1 h, pointwise curvature at about 1.3 to
  6 h. They differ in every cell.
- The position law is less steep in h and steeper in kappa than predicted.
- Measured as the smoothing applied, the curvature law has almost no h dependence. That is
  because the read-out itself smooths over a 2 h ball. Counting that ball in quadrature (s_eff)
  brings the h exponent to the prediction (0.38 [0.36, 0.41] against 0.40); the kappa exponent,
  -0.63 [-0.63, -0.62], still excludes -0.60.
- The s_eff variant was added after a one-seed pilot (seed 0, which is also in the full run), so
  it is exploratory.
- The jet arm (Monge radius tied to s) is consistent with the prediction, but 9 of its 21 cells
  sit at the edge of its grid (r up to 8 h) and are dropped, so the fit is censored.
- The 2.5 s kernel cutoff makes each smoothing pass's effective s about 0.9 of nominal; this
  changes prefactors, not the exponents or the ratio.

**Face means are different.** For the face mean on a closed sphere, the pointwise noise averages
out and only the shrinkage bias remains. The face-mean curvature optimum is therefore 0.35 to
0.75 h at h 4, and 0.35 to 2.7 h at h 2 (`face_mean_s_star_over_h`).

**Label noise (A6, `r2_noise.csv`; geometric mean over the 7 radii).**
- `lap`: s*_x grows 1.48x (p 0.1) and 1.76x (p 0.3) at h 4, and 1.39x and 1.61x at h 2.
- `lap`: s*_kappa stays within 0.91 to 1.09x.
- `taubin`: position grows 1.24 to 1.41x; curvature changes 0.74 to 0.95x.

## Flow beds: settings, error maps, references

**Selected s on seed 0** (`r2_flow_select.csv`). The face-curvature s is chosen by an
unnormalised quadratic mean over regimes, which curved faces dominate.

| quantity | family | c4 | c2 | a4 | c4, noise 0.2 |
|---|---|---|---|---|---|
| displacement | lap ray | 0.5 h | 1 h | 0.5 h | 1 h |
| displacement | taubin ray | 0.5 h | 1.41 h | 1 h | 1.41 h |
| face curvature | lap | 0 | 1.41 h | 0 | 0.5 h |
| face curvature | taubin | 0 | 2 h | 0 | 1 h |

**Displacement at lag 1, seeds 1 and 2** (`r2_flow_disp.csv`). Cells are bias / RMS in um.

| bed | h | abs(d)/h | D1 l1local | mesh lap ray | mesh taubin ray | D4 ind norm 1 h |
|---|---|---|---|---|---|---|
| sphR20 | 4 | 1.11 | -0.030 / 0.115 | -0.090 / 0.141 | -0.039 / 0.133 | -0.276 / 0.291 |
| sphR80 | 4 | 1.03 | -0.030 / 0.033 | -0.012 / 0.019 | -0.013 / 0.019 | -0.010 / 0.017 |
| plane_translate | 4 | 1.00 | -0.009 / 0.010 | +0.001 / 0.006 | +0.002 / 0.006 | +0.001 / 0.001 |
| cylinder_shrink | 4 | 1.13 | -0.061 / 0.110 | -0.053 / 0.117 | -0.053 / 0.117 | -0.052 / 0.119 |
| T1 sphere | 4 | 1.08 | -0.026 / 0.050 | -0.004 / 0.040 | -0.006 / 0.041 | -0.003 / 0.040 |
| T1 tricrystal | 4 | 0.64 | -0.027 / 0.037 | +0.014 / 0.018 | +0.015 / 0.020 | -0.000 / 0.005 |
| T1 Voronoi | 4 | 0.36 | -0.009 / 0.051 | -0.002 / 0.035 | -0.003 / 0.037 | +0.003 / 0.049 |
| T1v driven Voronoi | 4 | 0.58 | +0.012 / 0.078 | +0.012 / 0.092 | +0.012 / 0.092 | -0.039 / 0.375 |
| sphR20 | 2 | 2.22 | +0.030 / 0.061 | -0.057 / 0.058 | -0.012 / 0.021 | -0.041 / 0.042 |
| sphR80 | 2 | 2.05 | -0.022 / 0.022 | +0.001 / 0.002 | +0.003 / 0.003 | +0.008 / 0.008 |
| plane_translate | 2 | 2.00 | +0.010 / 0.010 | +0.003 / 0.004 | +0.004 / 0.004 | +0.000 / 0.001 |
| cylinder_shrink | 2 | 2.26 | -0.040 / 0.067 | -0.020 / 0.058 | -0.014 / 0.056 | -0.003 / 0.053 |
| T1 sphere | 2 | 2.17 | -0.030 / 0.031 | -0.007 / 0.010 | -0.005 / 0.009 | +0.004 / 0.008 |
| T1 tricrystal | 2 | 1.28 | -0.012 / 0.016 | +0.014 / 0.016 | +0.015 / 0.018 | +0.009 / 0.012 |
| T1 Voronoi | 2 | 0.71 | -0.007 / 0.034 | -0.000 / 0.011 | -0.001 / 0.010 | +0.002 / 0.010 |
| T1v driven Voronoi | 2 | 1.16 | +0.009 / 0.039 | +0.007 / 0.046 | +0.007 / 0.045 | -0.028 / 0.243 |

Mesh arms are at the selected s: lap 0.5 h at h 4 and 1 h at h 2; taubin 0.5 h at h 4 and
1.41 h at h 2. D4 ran with its default 3 sigma + B junction and wall mask; its large rows are
sphR20 at h 4 (R/h 5, at D4's floor, D-N69) and the driven Voronoi, where D4's own findings
show the mask hurts.

**Pooled paired comparison** (`r2_flow_assume.csv`, "reference"). Every lag and bed, seeds 1 and 2.

| h | D1 l1local RMS (um) | mesh lap ray RMS (um) | D1 minus mesh [95%] |
|---|---|---|---|
| c4 | 0.137 | 0.091 | +0.046 [0.015, 0.071] |
| c2 | 0.117 | 0.060 | +0.057 [0.029, 0.082] |
| a4 | 0.136 | 0.105 | +0.031 [0.004, 0.056] |

The mesh's s was chosen on seed 0, not on these seeds; D1 has no tuned setting. Per lag
(`r2_flow_assume.csv`, "reference per lag"; D1 minus lap ray, 95% intervals; 87-89% of the
pairs are network faces):

| spacing | lag | D1 | lap ray | taubin ray | D1 minus lap [95%] | n |
|---|---|---|---|---|---|---|
| c4 | 1 | 0.061 | 0.062 | 0.062 | -0.001 [-0.011, 0.013] | 344 |
| c4 | 2 | 0.124 | 0.090 | 0.092 | +0.034 [0.009, 0.063] | 228 |
| c4 | 3 | 0.274 | 0.153 | 0.159 | +0.121 [0.041, 0.188] | 112 |
| c2 | 1 | 0.034 | 0.030 | 0.029 | +0.005 [-0.004, 0.017] | 344 |
| c2 | 2 | 0.100 | 0.054 | 0.054 | +0.046 [0.022, 0.071] | 228 |
| c2 | 3 | 0.250 | 0.118 | 0.122 | +0.132 [0.062, 0.198] | 112 |
| a4 | 1 | 0.062 | 0.070 | 0.071 | -0.008 [-0.019, 0.004] | 344 |
| a4 | 2 | 0.123 | 0.105 | 0.106 | +0.018 [-0.006, 0.046] | 228 |
| a4 | 3 | 0.272 | 0.178 | 0.175 | +0.095 [0.021, 0.168] | 112 |

So at one snapshot interval D1 and the mesh tie at every spacing, as in R1 at h 4; the mesh's
pooled win comes from the longer steps, where D1's error grows with the step (A4 below).

**D4 against the mesh on beds without junctions** (sphR20, sphR80, plane_translate,
cylinder_shrink, T1 sphere; D4 minus lap ray):

| spacing | beds | lag | n | D4 / mesh (um) | D4 minus mesh [95%] |
|---|---|---|---|---|---|
| c4 | all 5 | 1 | 26 | 0.063 / 0.058 | +0.005 [-0.001, 0.017], tie |
| c4 | all 5 | pooled | 48 | 0.073 / 0.071 | +0.002 [-0.007, 0.020], tie |
| c4 | without sphR20 | pooled | 42 | 0.067 / 0.070 | -0.003 [-0.009, 0.001], tie |
| c4 | sphR20 only (below D4's floor) | pooled | 6 | 0.376 / 0.160 | +0.216 [0.109, 0.383] |
| c2 | all 5 | 1 | 26 | 0.024 / 0.026 | -0.002 [-0.007, 0.002], tie |
| c2 | all 5 | pooled | 48 | 0.023 / 0.027 | -0.005 [-0.008, -0.001], D4 better |

**By abs(d)/h bin** (`r2_flow_maps.csv`):
- Up to 0.5 voxels, D1 and the mesh tie within their intervals. At h 2 and 0 to 0.25 voxels, for
  example, D1 l1local scores 0.015 and mesh lap ray 0.019 um.
- From 1 voxel up, the mesh is lower:
  - h 4, 2 to 4 voxels: 0.116 against 0.225 um.
  - h 2, 4 voxels and up: 0.095 against 0.236 um.
- D1 l1face fails above 1 voxel (0.44 to 1.47 um), as in R1.

**Where D1 still wins:** sphR20 at h 4 (R/h 5) and the driven Voronoi.

**Curvature RMS on seeds 1 and 2** (`r2_flow_curv.csv`). Values are relative on curved beds and
per um on plane and network beds; face coverage in % in brackets.

| bed | h | D3 off r 2 h | D3 off r 3 h | D4 ind corr 1.5 h | mesh lap (selected s) | mesh taubin (selected s) |
|---|---|---|---|---|---|---|
| sphR20 | 4 | 0.0126 | 0.0263 | 0.0279 | 0.0824 | 0.0824 |
| sphR80 | 4 | 0.0030 | 0.0025 | 0.0055 | 0.0175 | 0.0175 |
| cylinder_shrink | 4 | 0.0260 | 0.0195 | 0.0045 | 0.0656 | 0.0656 |
| T1 sphere | 4 | 0.0036 | 0.0015 | 0.0018 | 0.0220 | 0.0220 |
| T1 tricrystal (per um) | 4 | 0.00042 | 0.00098 | 0.00163 | 0.00251 | 0.00251 |
| T1 Voronoi (per um) | 4 | 0.00106 (99) | 0.00084 (84) | 0.00197 (89) | 0.00349 | 0.00349 |
| T1v driven (per um) | 4 | 0.00232 | 0.00279 (91) | 0.00340 (95) | 0.00220 | 0.00220 |
| sphR20 | 2 | 0.0054 | 0.0029 | 0.0037 | 0.0699 | 0.0390 |
| sphR80 | 2 | 0.0026 | 0.0007 | 0.0015 | 0.0135 | 0.0109 |
| cylinder_shrink | 2 | 0.0048 | 0.0068 | 0.0030 | 0.0232 | 0.0188 |
| T1 Voronoi (per um) | 2 | 0.00024 | 0.00021 | 0.00035 | 0.00120 | 0.00075 |
| T1v driven (per um) | 2 | 0.00121 | 0.00176 | 0.00180 | 0.00095 | 0.00092 |

On curved faces, D3 and D4 stay 3 to 10 times below the mesh. On the driven Voronoi, the mesh is
the lowest of the five at both h.

## Assumption sets (`r2_flow_assume.csv`)

All tests are paired on the same faces, seeds and lags (seeds 1 and 2), with a bootstrap over
(bed, seed) and then faces.

- **A1 (boundary smoothness).** This is the s sweep itself:
  - Positions want 0.5 to 1.1 h (lap) or 1.3 to 3.6 h (taubin).
  - Displacement wants 0.5 to 1.4 h, because the shrinkage largely cancels between states.
  - Taubin dominates the static Pareto front.
- **A2 (curvature smoothness per face).** Pointwise curvature wants about 3 times the position
  scale. The face mean already averages, so it wants s near 0 at h 4.
- **A3 (junction pinning, lap, junction beds).**
  - Displacement: tie at every s, for example at c4 s 2 h: -0.034 [-0.055, +0.015] um.
  - Network curvature: worse at s >= 1 h at every spacing, for example at c2 s 2 h:
    0.00139 against 0.00074 per um.
  - Junction estimators are R3's job.
- **A4 (lag analysis, states 0 to 3).** The least-squares per-interval estimate beats the
  full-span estimate / 3 at every spacing:
  - mesh: c4 0.044 against 0.051 um, c2 0.029 against 0.039.
  - D1: c4 0.070 against 0.091.
  - It does not beat the mean of the lag-1 estimates: tie for the mesh; worse for D1 (c4 0.070
    against 0.047, because D1's lag-3 error per interval is the largest).
  - D1's error per interval does not fall as 1/lag (0.061, 0.062, 0.091 um at lags 1, 2, 3, c4).
    Its error grows with the step, as in R1.
- **A5 (volume consistency from voxel counts).** It worsens displacement at s <= 1 h on every
  spacing (c4 s 0: 0.167 against 0.094 um) and ties at s 4 h at c4 and a4. Under label noise
  0.2 it reaches 0.87 um.
  - The first flow pass used smoothed face areas, which free per-face smoothing shrinks. That
    gave up to 2.8 um, so A5 now uses raw areas. The pass was discarded and rerun.
- **A6 (label noise 0.2 at c4 on sphR20, plane_translate and Voronoi).**
  - Every estimator degrades:
    - D1 l1local: 0.119 to 1.21 um (flipped voxels count as swept volume).
    - D4: 0.054 to 0.215 um.
    - Mesh lap ray at 0.5 h: 0.043 to 0.204 um.
  - Selecting s under noise (lap 1 h, taubin 1.41 h) recovers part of it: 0.148 and 0.137 um,
    each better than the noise-free choice, interval below 0.
  - So noise doubles the displacement s. Statically it raises s*_x 1.4 to 1.8x and leaves
    s*_kappa unchanged.

## Anisotropic voxels, 4 x 2.3 x 2.3 um (D-N75; `r2_flow_aniso.csv`, `r2_aniso.csv`)

The extra bias is the anisotropic value minus cubic 4 um on the same beds, faces, seeds and lags.
Mesh arms use the c4-selected s.

| quantity | estimator | beds | extra bias [95%] | RMS a4 / c4 |
|---|---|---|---|---|
| displacement (um) | mesh lap ray 0.5 h | all | +0.002 [-0.013, 0.016] | 0.105 / 0.091 |
| displacement (um) | mesh lap ray 0.5 h | planes | -0.006 [-0.013, 0.001] | 0.016 / 0.007 |
| displacement (um) | D1 l1local | all | +0.011 [-0.002, 0.025] | 0.136 / 0.137 |
| displacement (um) | D1 l1local | planes | +0.041 [0.031, 0.054] | 0.049 / 0.012 |
| displacement (um) | D1 l1local | networks | +0.008 [0.001, 0.016] | 0.160 / 0.163 |
| curvature (relative) | mesh lap s 0 | curved single faces | +0.022 [0.010, 0.034] (bias -0.008 vs -0.030) | 0.047 / 0.054 |
| curvature (per um) | mesh lap s 0 | networks | -0.00004 [-0.00036, 0.00024] | 0.0024 / 0.0029 |

**Static spheres** (`lap`, at the cubic-4 s*):
- Position bias is within 0.05 um of cubic 4 for R >= 28 um. At R 20 um it is +0.15
  [0.04, 0.28] um.
- Position RMS is 0.08 to 0.25 um below cubic 4 (finer in-plane sampling), and 0.02 to 0.06 um
  above cubic 2.83 (about the geometric-mean spacing).
- Curvature bias at s* is within 0.03 relative of cubic 4 for R >= 20 um.

The extra bias is small against the noise. D3 and D4 assume cubic voxels and were not run.

## Reproduce

Beds as in R1, then:

```bash
uv run --group dev python -W ignore scripts/boundary_motion/t0/run_bed.py --out runs/t0 \
    --results runs/t0/results
uv run --group dev python -W ignore scripts/boundary_motion/t1/run_t1.py --out runs/t1 \
    --results runs/t1/results
uv run --group dev python -W ignore scripts/boundary_motion/t1v/run_t1v.py --out runs/t1v \
    --only driven --jobs 1 --results runs/t1v/results
uv run --group dev python -W ignore scripts/boundary_motion/r2/run_r2.py --out runs/r2
uv run --group dev python -W ignore scripts/boundary_motion/r2/run_r2_flow.py --out runs/r2 \
    --hkeys c4,a4
uv run --group dev python -W ignore scripts/boundary_motion/r2/run_r2_flow.py --out runs/r2 \
    --hkeys c2
uv run --group dev pytest -q tests
```

**Reproducibility.**
- Both scripts take `--results` and `--reanalyse` (redo the tables, plot and gate from
  `runs/r2/*.csv.gz` without meshing).
- Both reanalyses reproduce the committed files byte for byte.
- Three static runs, redone from scratch, reproduce their group rows exactly.
- Results: `r2_static_curves.csv`, `r2_sstar.csv`, `r2_exponents.csv`, `r2_twoscales.csv`,
  `r2_noise.csv`, `r2_pareto.csv`, `r2_aniso.csv`, `r2_static.png`, `r2_flow_disp.csv`,
  `r2_flow_curv.csv`, `r2_flow_select.csv`, `r2_flow_maps.csv`, `r2_flow_assume.csv`,
  `r2_flow_aniso.csv`, `r2_flow.png`, `r2_gate.json`. Together they take about 1.0 MB.

## Built

| piece | where |
|---|---|
| split faces, lap/taubin/pin smoothing with physical s, face-bounded jet read-out, A5 projection, A4 lag fit, displacement with normals computed once | `python/ggm/motion/recon_r2.py` |
| static sphere study, s* and exponent fits, two-scales ratio, anisotropic and noise tables, Pareto | `scripts/boundary_motion/r2/run_r2.py` |
| flow-bed study, selection on seed 0, error maps, assumption tests, anisotropic flows | `scripts/boundary_motion/r2/run_r2_flow.py` |
| tests (9) | `tests/motion/test_recon_r2.py` |

`recon_r1.py` was not edited. `DECISIONS.md` is touched only through the appended rows N72 to N75.

## Open items

- **Anisotropic D3 and D4.** Both assume cubic voxels. Their extra bias on 4 x 2.3 x 2.3 um is
  unmeasured.
- **D4 settings.** D4 ran with its default junction mask, which D4's findings show hurts on the
  driven Voronoi (0.24 to 0.37 um here); its sphR20 row at h 4 is below its R/h floor. Rank D4
  with the mask off on networks, or with a junction-aware face mean (R3), before S1.
- **Exponents.** The curvature match uses a post-hoc s_eff. A prespecified test needs a read-out
  ball that does not scale with h (or a jet radius tied to s, the `jet` arm, whose grid should
  extend past r = 8 h).
- **Mesh resolution.** Centroid meshes are uniform in seeding but not in triangle size (0.9 to
  3 um edges at h 4). s is physical, so this matters mainly below s about 1 h.
- **A5** with voxel-count volumes hurts. A version with soft (fractional) volumes, or one that
  constrains only grains away from walls, is untested.
- **Junctions (R3).** Free per-face smoothing pulls face rims inwards. Pinning does not fix
  network curvature.
- **Intervals.** Static intervals bootstrap over (seed, octant), but octants of one sphere share a
  mesh, so with 4 seeds they are probably narrow. Flow lags of 2 and more overlap within a seed.
  The `*_incl_sel_seed` columns of `r2_flow_disp.csv` and `r2_flow_curv.csv` include the
  selection seed and are not scored results.
- **Selection.** Flow settings are chosen on seed 0 and scored on seeds 1 and 2. The static s*
  is the estimand itself, not a selection. Bed choice (8 of R1's 20) and state count (4) are
  fixed by D-N72.
- **Shared-file overlap.** `DECISIONS.md` (rows N72 to N75 only).
