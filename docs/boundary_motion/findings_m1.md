# M1 findings: mobility and character recovery (headline metric)

Branch `feature/boundary-motion-m1`. **Status: not passed as pre-registered.**
- Pass: (a) class ratios, (c) injected outliers, faces against patches.
- Fail: (b) for the low-angle class (+15.0%, just over the line), (d) the pre-registered survival
  term (it overshoots), and the held-out law check on T1v and T1g.
- Coverage is the binding limit. D3 off r 2 h has a value on 12% of the face intervals (32% of
  the area); for the general class, 5% (17% of the area).
Decisions D-20261130-N111 to N115. Run: about 35 minutes on 3 cores.

![M1 on T2](results/m1_t2.png)

Panels, left to right:
- Velocity against D3 curvature for the in-regime faces, with the mixture + EIV lines (solid)
  and plain regression (dotted).
- Class M gamma per arm, relative to T2's own truth fit (grey band: clause b; dashed lines:
  assigned values).
- Class ratios per interval and pooled (bands: clause a).

## Setup

- **Input.** T2 anisotropic states 0-4 (498 to 104 grains, 1 um fine grid, periodic).
  Virtual experiment at h = 4 um, centre sampling, sampled periodically.
- **Placements.** Seeds 3, 4 and 5, each a random sub-voxel shift. They are pooled with
  weight 1/3; every arm uses the same rows, placements and bootstrap draws.
- **Arms (S1 default, N90).**
  - Displacement: mesh lap ray at s 0.5 h, with a ray-length cap of 3 h (N103, N112).
  - Cross-check: D1 l1local.
  - Curvature: D3 off r 2 h, with the mesh taubin 2 h interior mean as companion.
  - Classes come from the grain misorientations; they agree with the T2 truth classes 99.9%.
- **Rows.** A row is a face present in both measured states of an interval. Velocity y is the
  interval displacement over dt. Curvature x1 is the mean of the two states' D3 values.
  A row is in regime when D3 has a value at either state.
- **Model.** Per class, the latent curvature has a normal distribution (structural
  errors-in-variables); y = m_c kappa* + e. A broad background component on y is independent
  of curvature. Everything is fitted by maximum likelihood (the EM fixed point).
- **EIV by two indicators (N111).** D3 (loading 1) and the mesh companion (free loading) are
  both noisy measurements of the same curvature. With y, they identify the curvature noise
  without groundtruth.
  - Fitted D3 noise: tau1 = 0.0075 per um. The S1 network-face error, 0.0015 per um, is 5 times
    smaller.
  - The mesh reads lam = 1.25 times D3.
  - The background weight is 4.5%.
- **Bootstrap.** Over grains: a face of grains i and j gets weight (n_i + n_j) / 2.
- **What was seen first.** Before fixing the design I looked at placement 3: coverage, D3 error
  against truth (0.008 per um, about the curvature spread of 0.010 to 0.017) and plain
  regressions. One smoke run with 6 draws preceded the bootstrap run. Only the post-hoc survival
  variant was added after that.

## References

| quantity | twin | low angle | general |
|---|---|---|---|
| assigned (model mean), um^2/min | 0.45 | 0.60 | 1.00 |
| T2 truth fit: truth v vs truth kappa, states 0-4 | 0.485 | 0.652 | 1.101 |
| truth fit vs assigned | +7.7% | +8.6% | +10.1% |
| truth displacement / dt vs mean truth kappa, estimator rows | 0.432 | 0.628 | 1.031 |

The interval pairing on surviving faces reads near the assigned values. The instantaneous truth
fit carries T2's resolution bias of about 9% (N109). Short-lived faces raise the truth fit; see
the survival section.

## Class mobilities (`m1_t2_fits.csv`)

| arm | twin | low angle | general | ratios (twin, low angle) |
|---|---|---|---|---|
| headline: mesh ray, mixture + EIV | 0.522 [0.486, 0.560] | 0.750 [0.705, 0.798] | 1.147 [1.070, 1.218] | 0.455, 0.653 |
| D1 l1local, mixture + EIV | 0.547 | 0.787 | 1.279 | 0.428, 0.615 |
| tau1 fixed at the S1 value | 0.393 | 0.515 | 0.701 | 0.561, 0.734 |
| no EIV | 0.389 | 0.507 | 0.690 | 0.565, 0.736 |
| EIV, no background | 0.479 | 0.725 | 1.000 | 0.479, 0.725 |
| plain regression | 0.365 | 0.476 | 0.626 | 0.584, 0.760 |
| mesh ray vs truth kappa (diagnostic) | 0.407 | 0.605 | 0.966 | 0.422, 0.627 |

Reading:
- **Curvature noise is the problem, not velocity.** The mesh velocity against true curvature
  reads within 10% of assigned in every class.
- **Ignoring curvature noise fails badly.**
  - Plain regression is 25-43% low, and the ratios are off by 27-30%, because classes with less
    curvature spread are attenuated more.
  - The S1 noise level corrects almost nothing.
- **Two-indicator EIV fixes the ratios** (+1%, +9%) and brings the absolute values to +4% to +15%
  of the truth fit.
- **The low-angle class is the weak one.** It sits at +15.0% against the truth fit and +25%
  against assigned.
- **Truth displacement with D3 curvature through the same EIV reads 13-21% high.** Its ratios are
  right (-3%, +5%), so the identification by the mesh companion can over-correct where the two
  curvature errors are correlated.
- **D1 and the mesh tie** on ratios (differences under 4%, intervals contain 0).

## Clause (c): injected outliers (`m1_t2_outliers.csv`)

19 face intervals per placement (5%) get a uniform random velocity within +-3 times the 99th
percentile of |y|.
- With the background component: the ratios move +1.1% [-0.9, 4.4] and +0.8% [-1.0, 3.1], and
  the background weight rises from 4.5% to 7.1%. **Pass.**
- Without it: +23% and +18%.

## Clause (d): survival (`m1_t2_survival.csv`)

- **The bias is real.** In the truth at state k - 1, faces that vanish before k pull the fit up.
  General: all faces 1.109, survivors 0.986, short-lived 1.143.
- **Dropping vanished faces biases the fit low.** D1 velocity with truth curvature on survivors
  only: 0.973 (-12% against all faces).
- **The pre-registered term fails.**
  - The term: velocity d1 / t_life with T2 event times, curvature 2 kappa(k - 1), from a
    self-similar shrinking sphere.
  - On short-lived faces it reads 1.85 against 1.14 (+62%); taking d1 / dt instead reads 1.22
    (+7%).
  - Face areas are not the cause: the l1local a0 is 0.96 of truth.
- **Post hoc, not pre-registered.** Constant speed until the face vanishes (d1 / (3 t_life),
  kappa(k - 1)) reads 1.24 on short-lived faces and 1.165 pooled against 1.109.
- **In regime the term is empty.** 5 survival rows per placement have D3 curvature; adding them
  moves the in-regime class values by 1-3%.

## Faces against patches (`m1_t2_units.csv`)

Patches are 16 um cells. The comparison uses the same faces, D1 velocity and EIV + background.
- **Faces win.** Ratio errors are -10% and -9% for faces, against -31% and -16% for patches.
- **Intervals are narrower for faces:** 0.13 and 0.12 against 0.17 and 0.27.
- Faces stay the working unit (B1 closed for now, N114).

## Per interval and pooled (`m1_t2_intervals.csv`)

- **Early intervals are unstable.**
  - Interval 1 has 64 in-regime rows and only 14 of them general; it reads general 0.74 and
    ratios 0.72 and 0.96.
  - Interval 2 reads general 1.31.
- **Later intervals are close to pooled.** Interval 3: 1.18 (0.43, 0.65). Interval 4: 1.11
  (0.41, 0.62).
- **Pooled is better.** The spread between intervals follows coverage (in-regime rows grow from
  4% to 26% as grains coarsen), not a change in mobility.

## Held-out checks on exact beds (`m1_holdout.csv`)

Setup: D1 l1local and D3 off r 2 h, placements 3-5, one interval held out per fold. The score is
the area-weighted RMS of the prediction error divided by the RMS of the D1 error on the same rows.

| bed | law | ratio to D1 error | with truth inputs |
|---|---|---|---|
| T1v driven (D1 error 0.088 um, truth RMS 2.53 um) | m kappa + c_f (generating form) | 2.03 [1.70, 2.54] | 1.85 |
| T1v driven | c_f | 2.39 | 2.26 |
| T1v driven | c_f + b_f t | 1.06 [0.98, 1.16] | 0.64 |
| T1g (D1 error 0.24 um, truth RMS 2.04 um) | m kappa + c_f / c_f / trend | 9.6 / 9.6 / 13.5 | 9.7 / 9.6 / 13.3 |

- **T1v.** The generating form fails even with exact inputs. Mean curvature at the two ends of an
  interval does not represent the interval mean well enough. The fitted m is 53 against 100
  um^2 per interval.
- **The trend law is not the pre-registered law.** I named the primary laws after a T1v smoke run.
- **T1g.** No per-face law predicts a held-out interval: the parameters wander and fluctuate
  within intervals by design. The per-grain leave-one-face-out floor (N102, 0.20-0.28 of RMS)
  is also above 1.5 times the D1 error (0.11 of RMS).

## Limits

- **Coverage.** D3 off r 2 h needs balls of 8 and 16 um free of a third grain. At R/h about 5
  this keeps 12% of face intervals, mostly late and large faces, and only 5% of the general
  class. The stop rule applies: these are fits on the in-regime faces only.
- **The truth references disagree** by up to 10% (instantaneous against interval pairing,
  survivors against all), so (b) at 15% is not a sharp test.
- **The EIV identification assumes the D3 and mesh curvature errors are independent.** The
  truth-velocity diagnostic suggests they are not quite independent.

## Reproduce

```bash
uv run --group dev python -W ignore scripts/boundary_motion/m1/measure_m1.py --out runs/m1   # 2.5 min
uv run --group dev python -W ignore scripts/boundary_motion/m1/analyse_m1.py                 # 10 min
uv run --group dev python -W ignore scripts/boundary_motion/t1v/run_t1v.py --out runs/t1v \
    --only driven --results runs/t1v/results
uv run --group dev python -W ignore scripts/boundary_motion/t1g/run_t1g.py --out runs/t1g \
    --results runs/t1g/results
uv run --group dev python -W ignore scripts/boundary_motion/m1/holdout_m1.py                 # 3 min
uv run --group dev python scripts/boundary_motion/m1/plot_m1.py
uv run --group dev pytest -q tests                                                           # 177 pass
```

## Open items

- **Survival.** A grain-level term: MacPherson-Srolovitz rate from V(k - 1) and t_life, with a
  mean width and junction length from the mesh. Or adopt the constant-rate face term after
  testing it on a fresh run.
- **Coverage.** D3 at r 1.5 h, a junction-aware curvature, or curvature from triple-line conormals
  (the integral of kappa n over a face equals a rim integral) would reach small faces.
- **EIV.** A third curvature indicator (D3 at r 1.5 h, or D4) to test the independence assumption.
- **Held-out clause.** It needs restating for T1g; its own floor exceeds 1.5.
