# R1 findings: mesh baseline and head-to-head with D1 and D3

Branch `feature/boundary-motion-r1`. Every clause of the PLAN.md R1 judging rule is met. H1 is
confirmed against the baseline as specified at h = 4 um only, and it fails against the
bias-corrected mesh arm. H2 is confirmed. Decisions D-20261130-N57 to N60.

![R1 study](results/r1_study.png)

**Panel (a): face displacement.** Area-weighted RMS against |d|/h, over all flow beds pooled
(`r1_disp_regimes.csv`, class "all"). Arms shown: mesh differencing (sym, ray; prodh at
h = 2 um) and D1 (l1local, l1face, smooth).

**Panel (b): face curvature.** Relative RMS against R/h on curved single faces
(`r1_curv_regimes.csv`). Arms shown: Monge (orig, face3h; prodh at h = 2 um) and D3 off
(r = 2 h, 3 h). Monge prod-face3h at h = 2 um is left off the plot because its 6 um ball on
4 um facets has too few points; it stays in the CSV.

**Panel (c): mesh surface distance.** Distance from mesh vertices to the truth surface per
bed. Bars are the mean, ticks the p95.

Reproduce (beds: about 45 s, 70 s and 75 s; study 1286 s on 3 cores at load 10 to 20; 99 tests
in 22 s):

```bash
uv run --group dev python -W ignore scripts/boundary_motion/t0/run_bed.py --out runs/t0 \
    --results runs/t0/results
uv run --group dev python -W ignore scripts/boundary_motion/t1/run_t1.py --out runs/t1 \
    --results runs/t1/results
uv run --group dev python -W ignore scripts/boundary_motion/t1v/run_t1v.py --out runs/t1v \
    --only driven --jobs 1 --results runs/t1v/results
uv run --group dev python -W ignore scripts/boundary_motion/r1/run_r1.py --out runs/r1
uv run --group dev pytest -q tests
```

The study writes these files to `docs/boundary_motion/results/` (`--results` moves them):

- `r1_disp_summary.csv`: one row per bed, h, lag and estimator.
- `r1_curv_summary.csv`
- `r1_surface.csv`
- `r1_disp_regimes.csv`
- `r1_curv_regimes.csv`
- `r1_h2h.csv`: paired head-to-head.
- `r1_mesh_coverage.csv`
- `r1_gate.json`: includes the hypothesis tests.
- `r1_study.png`

`--reanalyse` redoes the pooling, head-to-head, tests, plot and gate from the face files in
`runs/r1`, without meshing.

## Gate

| clause | result |
|---|---|
| baseline numbers fixed (face displacement RMS/bias, face curvature RMS/bias, surface distance mean/p95, with intervals) on every bed | 15 flow beds for displacement and 20 beds for curvature and surface, at h = 4 and 2 um. 95% evaluator intervals over runs, then faces. T0 6 placements, T1 3, others 4 |
| head-to-head names the better family per regime | `r1_h2h.csv`: displacement per h, class and abs(d)/h bin; curvature per h and R/h bin, plus network and flat faces. Paired bootstrap over (bed, h, seed), then faces |
| H1: D1 with D2 beats mesh differencing for face-mean velocity at v dt near one voxel | **Confirmed** against the baseline arm at h 4. **Not confirmed** at h 2 (no difference). **Fails** against the ray arm (tie at h 4, mesh better at h 2) |
| H2: D3 beats Monge-patch curvature at R/h under 8 | **Confirmed** at h 4 and h 2 |
| whole study under an hour | 21 min |

## Hypothesis tests

Both tests are paired on the same faces, seeds and lags, with a bootstrap over (bed, h, seed)
then faces. The H1 regime is abs(d)/h in [0.5, 2), all flow beds, every lag. The H2 regime is
curved single faces with R/h < 8.

| test | h | mesh arm: RMS [95%] | direct arm: RMS [95%] | mesh minus direct [95%] | verdict |
|---|---|---|---|---|---|
| H1 | 4 | sym 0.227 [0.193, 0.264] um | D1 l1local 0.119 [0.089, 0.161] | +0.108 [0.080, 0.136] | confirmed |
| H1 | 2 | sym 0.063 [0.048, 0.075] | 0.054 [0.045, 0.062] | +0.009 [-0.006, 0.021] | no difference |
| H1 | both | sym 0.172 [0.134, 0.205] | 0.095 [0.073, 0.123] | +0.077 [0.053, 0.101] | confirmed |
| H1, ray arm | 4 | ray 0.111 [0.071, 0.158] | 0.119 | -0.008 [-0.024, 0.004] | no difference |
| H1, ray arm | 2 | ray 0.039 [0.028, 0.048] | 0.054 | -0.015 [-0.021, -0.007] | mesh better |
| H1, ray arm | both | ray 0.086 [0.055, 0.120] | 0.095 | -0.009 [-0.020, -0.002] | mesh better |
| H2 | 4 | orig 8.9% [6.3, 11.3] | D3 off r 2 h 3.3% [2.2, 4.3] | +5.6 [2.9, 8.3] points | confirmed |
| H2 | 2 | orig 23% [21, 25] (n 11) | 1.3% [0.9, 1.6] | +21.8 [18.9, 24.2] | confirmed |
| H2, 4 <= R/h < 8 (balls valid, D-N52) | both | orig 11.8% | 2.0% | +9.8 [7.0, 12.8] | confirmed |

**Reading H1.** The baseline as specified, closest-point signed distance (D-N58), loses at
h = 4 um. The cause is not noise. It is a systematic -4% bias: a closest-point distance to a
faceted surface is the true offset times the cosine of the facet tilt. Measuring the same
distance along the smoothed normal (arm `ray`) removes the bias. The ray arm ties D1 at
h = 4 um and beats it at h = 2 um.

The ray arm was added after a one-seed pilot (four beds, h = 4 um) had shown the bias. The
hypothesis arms (sym, l1local, Monge orig, D3 off r = 2 h) were fixed in the script before
that pilot.

## Better family per regime (`r1_h2h.csv`, kind "best")

In each regime, the lowest-RMS arm of each family is compared with a paired bootstrap. "Tie"
means the interval of the difference contains 0.

**Displacement, RMS in um, all flow beds pooled:**

| abs(d)/h | h 4: mesh best | h 4: D1 best | h 4: better | h 2: mesh best | h 2: D1 best | h 2: better |
|---|---|---|---|---|---|---|
| 0 to 0.25 | sym 0.050 | l1face 0.043 | D1 | prodh-ray 0.016 | smooth 0.013 | tie |
| 0.25 to 0.5 | ray 0.068 | l1face 0.055 | D1 | sym 0.023 | l1local 0.022 | tie |
| 0.5 to 1 | ray 0.076 | l1local 0.081 | tie | prodh-ray 0.033 | smooth 0.036 | tie |
| 1 to 2 | ray 0.136 | l1local 0.146 | tie | prodh-ray 0.043 | l1local 0.064 | mesh |
| 2 to 4 | ray 0.189 | l1local 0.210 | tie | ray 0.043 | l1local 0.066 | mesh |
| 4 and up | ray 0.154 | l1local 0.365 | mesh | prodh-ray 0.054 | l1local 0.139 | mesh |

**Displacement, by bed class:**

- **Planes.** D1 l1face wins up to 2 voxels at h 4 (for example 0.0028 vs 0.0091 um at
  abs(d)/h 0.5 to 1). Mesh ray wins from 2 voxels.
- **Networks.** D1 wins below abs(d)/h 0.5 at h 4. The two tie from 0.5 to 2. Mesh ray wins
  from 2 voxels, and at h 2 from 1 voxel.
- **Isotropic and confined.** The two tie at 1 to 2 voxels. Mesh ray wins at the largest
  steps.

**Curvature.** Relative RMS on curved faces; absolute per um on network and flat faces.

| regime | h 4: Monge best | h 4: D3 best | h 4: better | h 2: Monge best | h 2: D3 best | h 2: better |
|---|---|---|---|---|---|---|
| R/h < 4 | orig 15.2% | off r 2 h 5.6% | D3 | (meshes lost the R 7.5 um sphere) | | |
| R/h 4 to 8 | orig 5.8% | off r 2 h 2.1% | D3 | prodh-orig 3.0% | off r 2 h 1.3% | D3 |
| R/h 8 to 16 | face3h 2.7% | off r 3 h 1.1% | D3 | prodh-face3h 2.6% | off r 3 h 1.1% | D3 |
| R/h 16 to 32 | face3h 1.7% | off r 2 h 0.46% | D3 | prodh-face3h 1.7% | off r 3 h 0.31% | D3 |
| R/h 32 and up | | | | prodh-face3h 2.6% | off r 3 h 0.59% | D3 |
| network faces (per um) | face3h 0.0022 | off r 2 h 0.0015 | tie | prodh-face3h 0.0022 | off r 2 h 0.00072 | D3 |
| flat faces (per um) | orig 0.00095 | off r 2 h 0.00034 | D3 | orig 0.00048 | off r 2 h 0.00035 | tie |

## Baseline per bed

**Displacement at lag 1** (`r1_disp_summary.csv`). Cells are bias / RMS in um. Every bed is
scored over all its state pairs and seeds.

| bed | h | abs(d)/h | mesh sym | mesh ray | D1 l1local | D1 l1face | D1 smooth | mesh prodh ray |
|---|---|---|---|---|---|---|---|---|
| sphere_shrink | 4 | 1.2 | +0.183 / 0.188 | -0.029 / 0.049 | -0.028 / 0.060 | +0.378 / 0.535 | -0.088 / 0.115 | |
| sphR20 | 4 | 1.1 | +0.204 / 0.268 | -0.013 / 0.191 | -0.006 / 0.198 | +0.371 / 0.693 | -0.321 / 0.452 | |
| sphR80 | 4 | 1.0 | +0.179 / 0.179 | -0.009 / 0.013 | -0.026 / 0.028 | +0.657 / 0.807 | -0.003 / 0.012 | |
| cylinder_shrink | 4 | 1.2 | +0.159 / 0.247 | -0.062 / 0.200 | -0.055 / 0.199 | +0.097 / 0.598 | -0.071 / 0.207 | |
| plane_translate | 4 | 1.0 | -0.166 / 0.166 | +0.006 / 0.009 | -0.007 / 0.008 | +0.001 / 0.005 | +0.033 / 0.033 | |
| plane_slow | 4 | 0.25 | -0.041 / 0.042 | +0.001 / 0.009 | -0.003 / 0.003 | -0.000 / 0.002 | +0.008 / 0.008 | |
| plane_static | 4 | 0 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | |
| T1 sphere | 4 | 1.1 | +0.199 / 0.202 | -0.018 / 0.034 | -0.030 / 0.040 | +0.695 / 0.761 | -0.010 / 0.028 | |
| T1 cylinder | 4 | 1.1 | -0.218 / 0.297 | -0.042 / 0.217 | -0.027 / 0.212 | -0.303 / 0.663 | -0.040 / 0.223 | |
| T1 tricrystal | 4 | 0.64 | +0.095 / 0.116 | +0.005 / 0.008 | -0.038 / 0.047 | -0.078 / 0.095 | -0.058 / 0.090 | |
| T1 four grains | 4 | 0.18 | +0.000 / 0.058 | +0.001 / 0.072 | +0.006 / 0.060 | +0.004 / 0.058 | +0.009 / 0.074 | |
| T1 Voronoi | 4 | 0.35 | +0.021 / 0.084 | -0.003 / 0.039 | -0.007 / 0.052 | -0.005 / 0.047 | -0.015 / 0.119 | |
| T1v driven Voronoi | 4 | 0.56 | -0.001 / 0.176 | +0.013 / 0.088 | +0.011 / 0.081 | +0.026 / 0.100 | +0.013 / 0.118 | |
| sphere_shrink | 2 | 2.4 | +0.066 / 0.067 | +0.008 / 0.015 | -0.029 / 0.034 | +0.464 / 0.681 | -0.010 / 0.024 | -0.006 / 0.011 |
| sphR80 | 2 | 2.1 | +0.054 / 0.054 | -0.000 / 0.005 | -0.026 / 0.026 | +0.359 / 0.561 | +0.007 / 0.007 | -0.005 / 0.006 |
| cylinder_shrink | 2 | 2.4 | +0.064 / 0.080 | -0.020 / 0.057 | -0.040 / 0.066 | -0.359 / 0.452 | -0.006 / 0.053 | -0.026 / 0.064 |
| plane_translate | 2 | 2.0 | -0.039 / 0.041 | +0.000 / 0.011 | +0.006 / 0.009 | +0.001 / 0.007 | +0.012 / 0.014 | +0.002 / 0.008 |
| T1 sphere | 2 | 2.3 | +0.084 / 0.085 | -0.005 / 0.009 | -0.027 / 0.028 | +0.161 / 0.351 | +0.012 / 0.014 | -0.008 / 0.012 |
| T1 tricrystal | 2 | 1.3 | +0.052 / 0.064 | +0.005 / 0.011 | -0.018 / 0.024 | -0.038 / 0.049 | -0.007 / 0.027 | +0.015 / 0.020 |
| T1 four grains | 2 | 0.37 | +0.003 / 0.018 | +0.005 / 0.028 | +0.009 / 0.027 | +0.008 / 0.023 | +0.010 / 0.034 | +0.005 / 0.029 |
| T1 Voronoi | 2 | 0.71 | +0.010 / 0.037 | +0.000 / 0.021 | -0.007 / 0.034 | -0.005 / 0.030 | -0.012 / 0.063 | -0.001 / 0.017 |
| T1v driven Voronoi | 2 | 1.1 | +0.001 / 0.085 | +0.007 / 0.043 | +0.008 / 0.041 | +0.023 / 0.073 | +0.012 / 0.054 | +0.007 / 0.039 |

Notes on the displacement table:

- **Bias of the sym arm.** Its sign follows the motion. |d| is underestimated by 4.1% (plane)
  to 4.4% (sphere) at h 4, and by about 1% at h 2. The ray arm brings the plane to 0.23%
  relative RMS at h 4.
- **Four-grain flow map.** Sub-voxel steps (0.7 um) favour sym over ray, by 0.058 vs
  0.072 um at h 4. The smoothed normal adds noise where the step is far below the facet
  roughness.
- **Mesh rows with missing faces.** sphere_shrink, sphR12 and sphR20 have fewer scored mesh
  faces because of the lost enclosed grain (below). sphR12 at h 2 has no mesh rows at lag 1.

**Curvature** (`r1_curv_summary.csv`). Relative RMS, or absolute per um on flat and network
truth. The share of truth faces scored is in brackets.

| bed | h | Monge orig | Monge face3h | Monge prodh orig | Monge prodh face3h | D3 off r 2 h | D3 off r 3 h |
|---|---|---|---|---|---|---|---|
| sphere_shrink (R 40 to 22) | 4 | 1.9% (63) | 3.9% (63) | | | 0.57% | 0.23% |
| sphR12 | 4 | 17% (67) | 38% (67) | | | 1.3% | 18% |
| sphR20 | 4 | 6.3% (67) | 12% (67) | | | 0.93% | 2.5% |
| sphR80 | 4 | 2.2% | 0.46% | | | 0.36% | 0.25% |
| tilted cylinder R 10 / 20 / 40 / 80 | 4 | 9.9 / 3.2 / 0.95 / 8.5% | 27 / 4.8 / 0.95 / 3.0% | | | 9.5 / 1.8 / 0.48 / 0.19% | 30 / 4.4 / 0.93 / 0.34% |
| torus (tube 16) | 4 | 4.7% | 8.9% | | | 3.0% | 6.7% |
| T1 sphere | 4 | 2.4% | 0.59% | | | 0.39% | 0.14% |
| T1 cylinder (box axis) | 4 | 5.8% | 2.4% | | | 0.81% | 0.89% |
| T1 tricrystal | 4 | 36% | 63% | | | 16% | 29% |
| T1 Voronoi (flat, per um) | 4 | 0.0061 | 0.0030 | | | 0.0012 (96) | 0.00071 (79) |
| T1v driven Voronoi | 4 | 49% | 29% | | | 32% | 41% (90) |
| sphere_shrink | 2 | 2.4% (43) | | 2.1% (43) | 0.91% (43) | 0.36% | 0.12% |
| sphR80 | 2 | 0.73% | | 2.6% | 0.76% | 0.25% | 0.084% |
| tilted cylinder R 10 / 20 / 40 / 80 | 2 | 17 / 0.93 / 1.2 / 9.5% | | 1.2 / 5.2 / 0.71 / 9.7% | 4.7 / 0.76 / 1.0 / 2.0% | 1.9 / 0.43 / 0.15 / 0.17% | 4.4 / 1.0 / 0.25 / 0.089% |
| torus | 2 | 8.1% | | 1.0% | 1.6% | 1.1% | 1.5% |
| T1 sphere | 2 | 0.73% | | 3.4% | 0.59% | 0.37% | 0.17% |
| T1 Voronoi (flat, per um) | 2 | 0.0054 | | 0.0061 | 0.0031 | 0.00033 | 0.00033 (99) |
| T1v driven Voronoi | 2 | 41% | | 37% | 24% | 16% | 23% |

Notes on the curvature table:

- **Wall artefact in Monge orig.** Its neighbourhoods follow the grain's whole surface,
  including box-wall triangles and other faces across junction lines, as in the original.
  This is why the long tilted cylinder at R 80 um scores 8.5 to 9.5% while R 40 um scores
  under 1.2%. The face-only arm face3h avoids it, but it needs a ball well above the facet
  size: with 4 um facets at h 2, prod-face3h scores 7% to 100% of faces with large errors.
- **Network faces.** Both families sit at relative errors of 16% to 450% on the four-grain,
  tricrystal and driven faces, whose kappa is small (0.0006 to 0.003 per um). D3 is lower on
  every one.

**Surface distance** (`r1_surface.csv`), from mesh vertices to the exact surface or the truth
mesh:

| h | mean (um) | p95 (um) |
|---|---|---|
| 4 | 0.52 (planes) to 0.96 (T1 tricrystal) | 1.25 to 1.79 |
| 2 (prod) | 0.25 to 0.54 | 0.60 to 0.98 |
| 2 (prodh) | 0.25 to 0.53 | 0.62 to 0.98 |

Compared with the voxel boundary of Anneal0 (full_prod: 1.29 um mean), the synthetic beds sit
closer: about h/7 against the truth.

## Mesh coverage (`r1_mesh_coverage.csv`)

The production `--init image` loses the enclosed sphere grain in some placements, so the
mesh then has no face at all:

| bed | h 4 | h 2 |
|---|---|---|
| T0 sphere, 160 um box | 11 of 30 states | 17 of 30 |
| sphR12 | 4 of 12 | 8 of 12 |
| sphR20 | 4 of 12 | 3 of 12 |

No state lost a grain on sphR80, the T1 sphere, the torus, or any network, plane or cylinder
bed. Re-meshing one failing volume with `--init centroid` kept the grain; three other seeds of
`--init image` lost it in two of three runs (D-N57).

Fixed settings: the optimizers are off (surface within 0.004 um of the 60 s + 60 s run on a
test sphere), and the mesher seed is 0.

## Built

| piece | where |
|---|---|
| meshing, orientation from tetrahedra, closest-point and ray differencing, Monge jet port (orig, face2h, face3h), surface points | `python/ggm/motion/recon_r1.py` |
| study, pooling, paired head-to-head, hypothesis tests, plot, `--reanalyse` | `scripts/boundary_motion/r1/run_r1.py` |
| tests (7, one runs the mesher) | `tests/motion/test_recon_r1.py` |
| results | `results/r1_*.csv`, `r1_gate.json`, `r1_study.png` |

No shared module was edited. The mesher binary is used read-only from the owner's checkout.

## Open items

- **R2: mesh initialisation.** Use `--init centroid`, or check the mesh's grain count against
  the labels. Rerun the sphere beds afterwards.
- **R2: displacement estimator.** Make `ray` the mesh displacement estimator. Its smoothing
  scale (3 one-ring passes) was not tuned. It is noisier than sym on sub-voxel steps (four
  grains).
- **R2: Monge.** Bound the orig neighbourhoods to the face, or drop wall triangles. The face
  arms need a radius tied to the facet size, not to h.
- **R3: junction curvature.** Network and junction faces have no reliable curvature in either
  family (16% to 450% relative). A junction-aware estimator is needed there.
- **Not tested.** Corruptions (label noise, missing voxels), anisotropic voxels, and the
  original's arbitrary fitting origin.
- **Interval caveat (as in D1).** Lags of 2 or more overlap within a seed, so the evaluator
  intervals in `r1_disp_summary.csv` are slightly narrow. The regime and head-to-head
  intervals resample by (bed, h, seed).
- **Shared-file overlap.** `DECISIONS.md` is touched by this branch only through appended
  rows N57 to N60.
