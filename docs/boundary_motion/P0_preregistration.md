# P0: pre-registration for the real-data boundary-motion analysis (DRAFT, not signed)

Status: **draft for Frankie's sign-off.** Nothing in this file is in force until Frankie signs it
(section 9). Drafted by the loop on 2026-12-03 from the findings through E0b (decisions up to
D-20261130-N170). After signature, this file and the pipeline commit it names are frozen. Any
later change is a logged deviation, reported beside the result.

G-blind holds until signature: no velocity-curvature statistic, mobility, class ratio or test
below has been computed on real data. E0 and E0b read no real voxel.

## 1. Data and scope

- States: Anneal0 to Anneal5 of the Ni sample, five intervals (E1). The Anneal1 to Anneal5 files
  are still to be located (Q0, Frankie).
- Voxels: as reconstructed (`data/anneal0_4um.npz` format, 4 um). Unindexed voxels inside the
  sample are filled from the nearest grain, as in T3a.
- Region: inside the fitted cylinder wall (T3a mask rule, refit per state). Layers 22-47 are
  flagged and reported separately as well as pooled (rows Q2/Q3: narrower and noisier).
- Registration: the R5 arm (lattice rotation, exterior axis, axial least squares), the default
  since R4. G-reg was restated for now (N97); the registration residual is reported per interval.

## 2. Unit and quantity

- Unit of analysis: the **face** (one grain pair per interval), not the patch.
- Quantity: the **interval reduced mobility** M gamma of a class: interval normal displacement
  over dt, regressed on the mean of the two end curvatures. It is the quantity the estimator
  targets (X1). It is not the instantaneous M gamma: on simulation the instantaneous
  (read-back) law sat 4 to 17% above the interval truth, depending on dt and kinetics, and that
  offset cannot be measured from these data.
- Signs: d = -(signed distance to the same boundary in the next state), the same sign as D-N23;
  kappa = k1 + k2, a sphere of grain i has kappa = -2/R.

## 3. Pipeline (arms), frozen at a named commit

| quantity | arm (primary) | cross-check |
|---|---|---|
| meshing | production mesher, `--init centroid`; timeout and spares as in T3b | none |
| face displacement | mesh piece ray between lap 0.5 h meshes (`y_piece`, M1c) | D1 swept volume, l1local area |
| face curvature | rim-identity face curvature with M1b q-bin scale and validity | D3 integral invariant, r = 2 h (interior faces) |
| mobility fit | M1c headline `rc_hom_broad` (regression calibration, broad background) | M1c clause (g) arms, reported |
| grain level | D6 MacPherson-Srolovitz, per-grain median, error over assigned mobility | none |

The commit hash is filled in at signature. The full-volume changes from T3b (padded grain boxes,
face-by-face smoothing) are part of it; they were bit-identical on T2 and H1.

## 4. Classes and modes

- Classes over misorientation (`ggm.motion.properties`): twin = 60 deg about <111> within
  8.66 deg (Brandon); low angle = misorientation below 15 deg; general = the rest.
- Model: the mixture of the M1c fit, a sharp mode per class plus a broad background and an
  outlier component, fitted by EM. Under isotropy on average (ANALYSIS.md section 4) the model is
  scalar per mode: n.v | m ~ N(c_m + b_m kappa, s_m^2).
- No survival term (N128, N139).

## 5. Claims, in order of priority

1. **Class ratios** (primary): twin/general and low-angle/general interval M gamma.
   - Bar: the T3b ratio errors (0.2 to 3.5%), plus the differential dilution between classes
     computed under the noise bracket of section 6, plus the twin systematic. Computed before
     signature with committed code on simulation rows only (section 8).
2. **Absolute interval M gamma per class** (secondary).
   - Reference: matched-row interval truth, as in M1c and H1. This choice was made after seeing
     the simulation numbers (X1, N156) and is labelled post hoc. Read-back and the assigned
     values are always reported beside it on simulation.
   - Bias bar, provisional: the T3b-tier bar of X1 (-5.2%, sd 1.8; per class -3.2 to -7.4%),
     widened for the unknown real-to-simulation noise ratio F in [0.67, 1.5]. With a noise share
     of about 0.2 that gives roughly **-16% to +4%**. The exact bar is computed before signature
     (section 8) and replaces this estimate.
3. **D6 grain-level median**: a whole-grain cross-check of the absolute scale, no RMS band and no
   class split.

## 6. Error budget carried from simulation (no real-data term)

- Noise bracket F = Q_real / Q_sim in [0.67, 1.5]. Basis: between realizations the null-to-error
  map varied by up to about 30%; the noise model matched the half-difference null within 4 to
  17%; half resolution carries 2.1 to 2.5 times the full-resolution error variance (E0, E0b).
- Twin systematic: the twin cells' noise variance scaled by (1 + u) and by 1 / (1 + u), with
  u = 0.68 / 0.35 / 0.83 for face sizes 16-64 / 64-256 / >=256 h^2 (E0b). The larger change in the
  twin class and in the twin/general ratio is added to their bars.
- Large-face displacement: a 10 to 15% systematic on the displacement noise of faces of 256 h^2
  or more (the M_y jump recurred in E0 and E0b).
- Simulation-tier limits stated with every result: the T3a checks that missed (low-angle slope
  1.11 to 1.13 over assigned, Herring end bins, wall angles at the first state); the 2 um
  truth's own error; one microstructure (A and A2 share the start geometry).

## 7. Outlier rule and tests

- **Outliers.** Primary: the frozen M1c broad background (3 p99(|y|)^2 floor) is the only outlier
  model. Secondary robustness fit: flag faces with |y - median| beyond 4 robust sd per size bin
  and refit without them. On simulation the null displacement has 4.3% beyond 4 robust sd
  (5.5 to 5.7% for faces under 16 h^2), against 0.006% for a Gaussian. If the real flag rate
  exceeds 6.5%, the flagged fit is reported beside the headline.
- **Isotropy** (ANALYSIS.md section 4): net transverse drift; directional speed n^T A n against a
  multiple of the identity; full against scalar model by 2 (log L_full - log L_iso) with a
  reference from resampling whole grains. Axial drift is not testable.
- **Network** (ANALYSIS.md section 10): test 1, residual correlation on the face graph against a
  shuffle null within type; test 2, MacPherson-Srolovitz with and without the triple-line term;
  test 4, the counterfactual, using T3a C (equal M and gamma from the measured start) through
  the same pipeline. Test 3 (coupling parameter) is exploratory and labelled so.
- **Intervals**: grain bootstrap, plus the spread over the five intervals as the between-interval
  variance. Placement spread on simulation is a lower bound and is stated as such.
- No displacement estimator is ranked by a velocity-curvature statistic.

## 8. To finish before signature (loop work, simulation only)

1. Compute the absolute and ratio bars of sections 5 and 6 with committed code: the noise share s
   per class on T3a A and A2 rows, the dilution under F in [0.67, 1.5], and the twin systematic.
   Replace the provisional numbers above.
2. Fill in the frozen pipeline commit and the grader for E1.
3. Optional, only if Frankie chooses it (section 9): one geometry-only real-data null read
   (odd against even layers of Anneal0), pooled k^ mixture and y_piece only, using the committed
   E0b step-2 code. It may only widen the bars: final bar = max(simulation-only bar, bar widened
   by the real null). It would also give the real null tail rate against 6.5%, the label-noise
   level and which simulation tier the data resemble. The pooled maps passed on the
   same-composition hold-out (upper bounds up to 1.18); the per-class fail was at the judge's
   resolution limit (E0b review).

## 9. Sign-off

Choices for Frankie:
- Sign this draft as written, or with changes.
- The optional real-data null read in section 8.3: include it (widen-only) or leave it out.
- Q0: where the Anneal1 to Anneal5 files are.

Signed: ________ (Frankie), date ________. Frozen commit: ________.
