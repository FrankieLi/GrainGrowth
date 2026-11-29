# Boundary motion: analysis

Owner: Frankie. Written 2026-11-29 from the cloud thread on boundary velocity distributions.
Status: design only. Nothing in this file has been run on data. The plan that follows from it
is `PLAN.md`; the saved state is `STATE.md`. The full derivations, with figures, are in the
Claude doc "Estimating grain boundary velocity distributions from snapshots"
(https://claude.ai/artifact/4pCFG8yNSHpF4Z9gCqDdcD, sections 1 to 10.4). Sections 8 to 11 below
exist only here and in the chat.

Inline symbols are written in code font. Display formulas are LaTeX between `$$` lines.

## 1. Summary

- A boundary's motion is measured as a **signed normal displacement** between two states. Only
  the normal part is defined for a geometric surface.
- Boundary types are modelled as a **mixture of a few sharp modes**, to which a broad background
  and an outlier component must be added. Each mode has its own velocity statistics. The fit is
  by maximum likelihood (EM).
- Under the owner's assumption that motion is **isotropic on average**, the mean velocity vector
  of every mode vanishes in the sample frame. The model becomes scalar: a normal velocity per
  mode, a curvature term, and a scatter. Isotropy also becomes a hypothesis the data can reject.
- **Registration** of two states is a rigid transform with six freedoms. The cylinder exterior
  fixes four. The rotation about the axis and the shift along it must come from the grains.
- In the 2021 study the typical displacement per interval is about **one voxel**, and the
  alignment was done in whole-voxel steps without rotation. Registration error is therefore the
  size of the signal. Sub-voxel, rotation-aware registration is the first thing to get right.
- For the same reason the unit of analysis should be the **face** (one grain pair), not the
  patch. Patch-level displacements are mostly noise at this resolution.
- Reusing the Ni scans makes this a **robustness reanalysis**, not a strict replication. The
  mesher, the segmentation settings, the velocity estimator and the inference are independent.
  The raw data and the reconstruction are shared.
- Whether the **network** matters beyond a face's own type and curvature is testable in four
  ways, two of which run on the fitted model with no new machinery.
- Going **end to end from the raw images** removes the differencing of two reconstructions and
  gives an error bar per face.

## 2. What is measured

**Data.** Each state `k` gives a label field `g_k(x)`: the grain that owns each point. A *face*
is the interface between one pair of grains. A *patch* is a small piece of a face, in practice
a boundary triangle of the mesh, with area `a_p`, unit normal `n_p` and position `x_p`.

**Swept volume (per face).** Count the volume that changes owner between two states:

$$
T_{ij} = \mathrm{vol}\{\, x : g_k(x) = i,\; g_{k+1}(x) = j \,\}
$$

The net exchange is `T_ji - T_ij` (signed, antisymmetric, sums to the grain volume change).
The gross exchange is `T_ij + T_ji`. Divided by the mean face area and the time step, the gross
form is exactly Eq. 2 of the 2021 study:

$$
v_{\mathrm{gross}} = \frac{T_{ij} + T_{ji}}{\bar{A}_{ij}\, \Delta t}
$$

The gross form is unsigned, so noise and misregistration can only raise it.

**Signed distance (per patch).** Let `phi_k(x)` be the signed distance from `x` to the boundary
in state `k`, negative on the side that `n_p` points away from. The displacement of a patch is

$$
d_p = -\,\varphi_{k+1}(x_p)
$$

A positive `d_p` means motion along `+n_p`. For small displacements this equals the local swept
volume per unit area.

**When it is valid.** With voxel size `h`, speed `v`, time step `dt` and grain radius `R`:

$$
h \ll v\,\Delta t \ll R
$$

The left condition gives signal above noise. The right one keeps the linearisation valid and
avoids topological events. The Ni data sit at the left edge of this window (section 8.2).

**Registration error.** A residual rigid shift `u` adds a false displacement `u . n_p` to every
patch. Over a closed grain surface this integrates to zero, so grain volumes are unaffected,
but local and face values are biased.

**Events.** If a face exists in only one of the two states, its displacement is undefined. Such
faces are flagged and kept out of the velocity statistics. Fast boundaries vanish more often,
so dropping them biases the fit toward slow velocities unless a survival term is added.

## 3. Statistical model

### 3.1 Generative model

Type `theta_p` of a patch (misorientation and plane, five parameters):

$$
\theta_p \sim \sum_{m=1}^{M} \pi_m\, \mathcal{N}(\mu_m, \Sigma_m)
$$

Velocity given the mode, and the observation:

$$
v_p \mid m \sim \mathcal{N}(u_m, S_m), \qquad
d_p = \Delta t\; n_p \cdot v_p + \varepsilon, \quad \varepsilon \sim \mathcal{N}(0, \sigma^2)
$$

Integrating out the velocity:

$$
d_p \mid m \sim \mathcal{N}\!\left(\Delta t\; n_p \cdot u_m,\; s_{pm}^2\right), \qquad
s_{pm}^2 = \Delta t^2\, n_p^{\top} S_m\, n_p + \sigma^2
$$

### 3.2 Likelihood and EM

$$
\ell_{pm} = \pi_m\; \mathcal{N}(\theta_p; \mu_m, \Sigma_m)\;
            \mathcal{N}\!\left(d_p; \Delta t\; n_p \cdot u_m, s_{pm}^2\right), \qquad
\log L = \sum_p a_p \log \sum_m \ell_{pm}
$$

E-step: `r_pm = l_pm / sum_m' l_pm'`. M-step for the types: `pi_m`, `mu_m`, `Sigma_m` are
area-weighted means and covariances with weights `a_p r_pm`. M-step for the velocity is a
weighted least-squares solve:

$$
\Big(\sum_p w_{pm}\, n_p n_p^{\top}\Big)\, u_m = \sum_p w_{pm}\, n_p\, \frac{d_p}{\Delta t},
\qquad w_{pm} = \frac{a_p\, r_{pm}\, \Delta t^2}{s_{pm}^2}
$$

`S_m` and `sigma` have no closed-form update; use a numerical step or fix them from section 3.4.
Because the modes are sharp, `r_pm` is almost fixed by the type alone. The problem then nearly
decouples: cluster the types, then run one regression per cluster.

The result is the velocity distribution

$$
P(v) = \sum_m \pi_m\, \mathcal{N}(v; u_m, S_m)
$$

### 3.3 Identifiability

Each patch reveals only `n_p . v`. A full vector `u_m` needs normals that span 3D within the
mode, and it needs `u_m` to be fixed in the sample frame. If the velocity is fixed relative to
the boundary plane, only its normal part is recoverable. Section 4 removes this problem.

### 3.4 Several states

With more than two states, displacements can be measured at several lags `tau`:

$$
\mathrm{Var}(d_p \mid m, \tau) = \tau^2\, n_p^{\top} S_m\, n_p + \sigma^2
$$

Fitting several lags separates true scatter from measurement noise. Variance growing as `tau`
instead of `tau^2` means the motion is diffusive, not steady.

### 3.5 Changes forced by the 2021 data (section 8)

- **Faces, not patches, are the unit.** Aggregate `d_p` over a face (area-weighted mean) before
  the fit. Error bars need one unit per face in any case, since patches are correlated.
- **Add a broad background mode and an outlier component.** The coherent twin is a sharp mode,
  but the interesting velocities sit in rare types. Reconstruction artifacts give a long tail.
- **Noise depends on direction** when voxels are not cubic. Replace `sigma^2` by
  `n_p^T Sigma_voxel n_p`. Otherwise the isotropy tests give false positives.
- **Pooled intervals are not independent.** The same face appears in up to five intervals.

## 4. Isotropy on average

Owner's assumption (2026-11-28): with many grains, boundary motion has no preferred direction
in the sample frame. A departure would be a result in itself.

**Statement.** The displacement vector of a patch is `d_p n_p`; it does not depend on the sign
convention of the normal. Averaged over the network it has no rigid part:

$$
\mathbb{E}\Big[\sum_p a_p\, d_p\, n_p\Big] = 0, \qquad
\mathbb{E}\Big[\sum_p a_p\, d_p\, (y_p \times n_p)\Big] = 0
$$

**Consequences.**

1. These are the normal equations of least-squares registration. Least squares is therefore
   unbiased, and its error falls as one over the square root of the number of faces.
2. A type is defined in the crystal frame. Under isotropy each type occurs at every sample
   orientation, so `u_m = 0` for every mode. A direction can then be defined only relative to
   the boundary itself: toward one of the two grains, or toward the centre of curvature.
3. The model reduces to a scalar one:

$$
n_p \cdot v_p \mid m \sim \mathcal{N}\!\left(c_m + b_m\, \kappa_p,\; s_m^2\right)
$$

`c_m` is the mean normal velocity of the mode (defined only when the type distinguishes the two
grains), `b_m` the reduced mobility, `kappa_p` the signed mean curvature, `s_m` the scatter.

**Tests of isotropy.**

| test | statistic | isotropy predicts |
|---|---|---|
| net drift across the axis | area-weighted mean of `d_p n_p`, transverse part | zero (the exterior fixes this frame independently) |
| net rotation about the axis | area-weighted mean of `d_p a . (y_p x n_p)` | zero (testable only if lattice orientations fix the rotation) |
| mode velocity | fitted `u_m` per mode | zero for every mode |
| directional speed | mean of `d_p^2` against normal direction, fitted as `n^T A n` | `A` proportional to the identity |

A net drift along the axis cannot be tested: the axial shift absorbs it, unless a fiducial mark
or an end face is visible. Overall test: fit the full model of section 3 and the scalar model,
and compare `2 (log L_full - log L_iso)` against a reference built by resampling whole grains.

## 5. Registration

### 5.1 Setup

The transform `T(x) = Q x + b` carries a point of state 0 into the frame of state 1. Then
`d_p(T) = -phi_1(T x_p)`. A small error `(db, dw)` adds a false displacement

$$
\delta d_p = -\, n_p \cdot \left(\delta b + \delta\omega \times y_p\right), \qquad y_p = T x_p
$$

It cannot be seen on one patch. It is a coherent pattern over the whole network.

### 5.2 The cylinder

The lateral surface does not migrate. Requiring its image to lie on the lateral surface of the
other state fixes the direction of the axis (two freedoms) and its position (two freedoms).
The rotation `psi` about the axis and the shift `h` along it map the cylinder onto itself and
stay free. The two fitted radii should agree; a mismatch reveals a scale error.

$$
E_{\mathrm{ext}}(T) = \frac{1}{A_{\mathrm{ext}}} \int_{\partial V_0^{\mathrm{lat}}}
\left(\mathrm{dist}(T x, \ell_1) - R_1\right)^2 dA
$$

### 5.3 Criteria for `psi` and `h`

| option | based on | strength | weakness |
|---|---|---|---|
| label mismatch on the overlap (= least swept volume) | normal | robust, static boundaries dominate, needs no mesh | blind to sliding along a boundary; this is the 2021 criterion |
| least squares on face displacements | normal | fast, closed-form steps, unbiased under isotropy | sensitive to outliers |
| model residual (likelihood of section 3) | normal | moving modes do not bias the fit | needs the gauge condition below |
| Frechet, worst case | matching | sees tangential misfit at triple lines | set by the fastest boundary; costly in 3D |
| Frechet, integral | matching | closed-form transform for a given matching | matching recomputed each step |
| Frechet on triple lines only | curves | cheap, sharp for `psi` and `h` | triple lines also migrate |

The mismatch must be divided by the overlap volume, with a lower bound on the overlap;
otherwise shrinking the overlap lowers the criterion.

With the cylinder constraint, a small correction changes each displacement linearly (`a` is the
unit axis, `y_p` is measured from the axis). Each refinement is a 2 x 2 weighted least squares:

$$
d_p(\psi + \delta\psi,\, h + \delta h) \approx d_p - \delta h\,(a \cdot n_p)
 - \delta\psi\; a \cdot (y_p \times n_p)
$$

### 5.4 Gauge

If mode velocities were vectors in the sample frame, a shift along the axis would be
indistinguishable from a common axial velocity. Isotropy removes this freedom (section 4).
Lattice orientations fix the rotation physically, since migration does not rotate the lattice.
Only the axial shift still rests on the grains.

### 5.5 Joint objective

$$
(T^{*}, \Theta^{*}) = \arg\max_{T,\,\Theta}\; \log L\big(\Theta;\, d(T)\big)
 - \lambda\, E_{\mathrm{ext}}(T)
$$

Loop: segment both states; fit the cylinder; coarse search for `psi` and `h` (orientation match,
label overlap); measure `d_p(T)`; fit the modes by EM at fixed `T`; re-register on the
residuals; repeat until `T` and `log L` settle. Checks at the end: no rigid part left in the
residuals; triple-line Frechet distance close to the largest normal displacement; volume
balance inside the overlap.

## 6. Frechet distance as an alternative displacement

A matching `sigma` is a continuous one-to-one map from the surface in state `k` onto the
surface in state `k+1` that sends triple lines to triple lines.

$$
d_F(\Gamma_k, \Gamma_{k+1}) = \inf_{\sigma}\, \sup_{x \in \Gamma_k} \lVert \sigma(x) - x \rVert,
\qquad \max_p |d_p| \le d_F
$$

**Gives:** a vector displacement per patch; a test of the normal-motion assumption (ratio of
`d_F` to the largest normal displacement); a true metric, so summed step distances can be
compared with the end-to-end distance over several states; a topological check, since a
matching exists only if the topology is unchanged.

**Does not give:** physical tangential motion away from features (a flat patch sliding along
itself leaves the surface unchanged); a unique field (only the worst case is fixed; an integral
version selects one); robustness to noise; a cheap exact algorithm in 3D (polynomial for
curves, NP-hard for triangulated surfaces).

**Use here:** on triple lines only, as an independent check of registration and of tangential
misfit. The mesher already writes the junction lines (`mesh.features.polylines.txt`).

## 7. Relation to MacPherson-Srolovitz

Integrating the curvature law over one grain, with 120 deg triple lines:

$$
\frac{dV}{dt} = -2\pi M\gamma \left(L - \tfrac{1}{6} E\right)
$$

`L` is the mean width of the grain and `E` its total triple-line length. In 2D the same
integral gives von Neumann-Mullins (`n - 6`). Check the conventions for `L` and for the
curvature against the original paper before use; they differ by factors of two between texts.

Two uses. First, summing `a_p d_p` over a grain gives its volume change, so the relation is a
per-grain check that needs only `L` and `E`, not local curvature. Second, the `E` term is the
network's contribution (section 10). With type-dependent mobility the mean width no longer
factors out; the relation is the limit of one mode.

## 8. The reference study

Bhattacharya et al., "Grain boundary velocity and curvature are not correlated in Ni
polycrystals", Science 374, 189 (2021), doi 10.1126/science.abj3210. Read from the submitted
preprint and its supplement (May 2021), supplied by the owner.

### 8.1 Method facts

| item | 2021 study | this repository |
|---|---|---|
| data | Ni, six states, about 30 min anneals at 800 C | Anneal0 so far (`data/anneal0_4um.npz`) |
| voxels | 2.3 x 2.3 x 4 um | 4 um cubic (70 x 307 x 336); in-plane triangles 5.6 um |
| grain threshold | 2 deg, grains of at least 27 voxels | 0.5 deg, components under 8 voxels dropped |
| grains | about 2,500 | 2,430 |
| alignment | whole-voxel translation, up to +-4 voxels per axis, least mean voxel disorientation; no rotation | section 5 |
| mesh and curvature | DREAM.3D mesh, smoothing and curvature | CGAL 6.2 port of the XDM mesher (production arm D-N4); curvature programs not ported yet |
| velocity | Eq. 2, gross swept volume per face, unsigned | signed distance per face; swept volume for comparison |
| faces | 53,775, cut to 51,794 (velocity above 1 um/min; curvature above 0.6 per um) | to be measured |
| type analysis | apertures of 5 deg (misorientation) and 7 deg (plane) | mixture model, plus the same apertures for comparison |
| inference | scatter plot and binned means; linear fit, correlation coefficient 0.17 | likelihood with a noise term |

The 2021 study reports that the net (minus) form of Eq. 2 gives smaller velocities but the
same conclusions. Faces from all five intervals are pooled.

### 8.2 Signal size and noise budget

- Mean velocity 0.1 um/min over 30 min is **3 um per interval**: about 1.3 voxels in-plane and
  0.75 voxel along the coarse axis of that study. The peak of the velocity histogram is lower,
  near 0.05 um/min by eye from Fig. S1A.
- Whole-voxel alignment leaves a residual of up to half a voxel, 1.15 to 2 um, which is
  **0.04 to 0.07 um/min**: the size of the typical velocity. (Own arithmetic, not from the
  paper.)
- The production mesh here sits **1.29 um mean (95th percentile 2.23 um)** from the measured
  voxel boundary (`docs/autoresearch/findings_full_prod.md`). This is a fit error against the
  voxels, not against the true boundary, which is not known. A difference of two meshes has
  noise comparable to the signal per patch.
- The staircase index of the production mesh is 0.109 against 0.011 for a smooth random
  surface. Normals are therefore biased toward the voxel axes. This affects the plane part of
  the boundary type and the directional tests of section 4.

### 8.3 What this means for our methods

Stronger than the 2021 method:

- Signed displacement with an explicit noise term, where the unsigned gross velocity has a
  positive noise floor.
- Sub-voxel registration with rotation and the cylinder exterior.
- Signed curvature, which allows a direct test of motion toward the centre of curvature.
- Lag analysis over six states.

Weaker, or at risk:

- Patch-level estimates are noise-dominated at this resolution. Use faces.
- Gaussian modes are fragile against the long velocity tail. Add an outlier component.
- A few sharp modes capture the twin but bury the rare, fast types in the background.
- The per-patch normal displacement misses lateral change of face area. A later study from the
  same group on alpha-Fe reports lateral change comparable in size to normal motion.
- Patches and faces are modelled as independent, so the network explanation offered by the
  2021 study cannot be tested without section 10.

## 9. Independence of a reanalysis

| stage | independent? | note |
|---|---|---|
| raw data | no, if the Ni scans are reused | new scans would make it a strict replication |
| reconstruction | no | forward modelling in both; a second code or objective would help |
| segmentation | partly | different threshold (0.5 vs 2 deg), size cut and voxel grid |
| grain matching | no | both rely on lattice orientation; low risk |
| registration | partly | label mismatch is the 2021 criterion; the cylinder exterior and the rotation are new |
| mesh and normals | yes | different mesher; smoothing and staircase behaviour still need a check |
| velocity | yes for signed distance; no for swept volume | swept volume equals Eq. 2 |
| curvature | yes, if not computed as in DREAM.3D | use two estimators and report their agreement |
| type analysis | partly | same five parameters; different statistics |
| inference | yes | likelihood against binned correlation |
| analyst | no | the owner worked on the original; fix filters and tests in writing first |

With the same scans this is a robustness reanalysis. The strongest design runs both pipelines
on both datasets, which separates method effects from data effects.

Two curvature estimates have a further use. Noise in curvature weakens any observed
correlation with velocity even if the true one is strong. The agreement of two independent
estimates measures that noise and allows a correction.

## 10. Does the network matter?

Two meanings must be kept apart. **Kinematic:** three faces share each triple line, so their
motions there are tied; this holds for any motion and is a consistency check. **Dynamic:** a
face's velocity depends on its neighbours beyond its own type and curvature; this is the
question. In ideal curvature flow on a network the local law still holds at every point; the
network changes the shapes, not the law. A lost correlation therefore needs a non-local
measurement (face averages, finite time step), junction drag, or anisotropy.

Tests, cheapest first:

1. **Residual correlation on the face graph.** Fit the independent model. Correlate the
   residuals of faces that share a triple line, against graph distance. Null: shuffle residuals
   among faces of the same type.
2. **MacPherson-Srolovitz with and without the triple-line term.** The gain in explained
   grain-volume change when the `E` term is added measures the network at grain level.
3. **A coupling parameter.** Let each face's velocity depend on its neighbours' residuals with
   strength `rho`; `rho = 0` is the current model. The fit gives a variance partition: own
   type, own curvature, neighbours, noise.
4. **Simulation counterfactual.** Run ideal curvature flow from the measured start state and
   pass it through the identical measurement pipeline. If the correlation is lost there too,
   the cause is the measurement and the geometry. Follow-up work reports that curvature-only
   simulations started from the Ni structure lose the correlation while alpha-Fe keeps it.

Cautions: a segmentation error at a triple line is shared by three faces and mimics coupling
in test 1; registration error is coherent by normal direction, not by adjacency, so the two
can be told apart; tests 1 and 3 should use faces.

## 11. End to end from the raw images

The raw nf-HEDM images are available and are reconstructed with IceNine in a separate thread.

| level | what it does |
|---|---|
| 1. chain with errors | reconstruct each state, register, segment, mesh, measure; carry the per-voxel confidence forward so each face has its own noise |
| 2. differential reconstruction | reconstruct state 0 in full; for later states keep the grain orientations and refit only a narrow band at the boundaries, each voxel choosing among its neighbours' orientations |
| 3. direct fit | treat the displacement of each face as the unknown, simulate the images it predicts, compare with the measured ones; the mode fit joins the same objective |

Gains: physical registration (the lattice does not migrate, so orientations fix the rotation);
sensitivity below the voxel size if the detector pixels are finer than the voxels (to be
checked for this dataset); an error bar per face; alignment, segmentation and meshing all
replaced, so only the raw data and the reconstruction code stay shared.

Safeguards for an automated loop: a synthetic ground truth (simulate growth, simulate its
images with noise, score the recovered motion); held-out images (fit on one detector distance,
score on another); and a blind objective, never the velocity-curvature correlation.

Cross-check with no segmentation: integrated spot intensity scales with grain volume, so grain
volume changes can be estimated from intensities alone.

## 12. Assumptions and open questions

- Motion is isotropic on average (owner, 2026-11-28). Tested in section 4, except axial drift.
- The sample is rigid between states; a radius mismatch is a check, not a fitted scale.
- Lattice orientations are available per grain and do not rotate measurably.
- Are the scans here the same as in the 2021 study? The in-plane sampling differs in the two
  descriptions (5.6 um triangles here, 2.3 um voxels there).
- Is the cylinder exterior inside the reconstructed volume for every state?
- Is there any fiducial or end face that would fix the axial shift?
- Conventions in the MacPherson-Srolovitz relation (section 7).
- Detector pixel size against voxel size (section 11).

## Sources

- Claude doc: https://claude.ai/artifact/4pCFG8yNSHpF4Z9gCqDdcD
- Bhattacharya et al., Science 374, 189 (2021), doi 10.1126/science.abj3210; preprint and
  supplement of May 2021.
- Later alpha-Fe study from the same group (method details, lateral motion, simulation):
  https://par.nsf.gov/servlets/purl/10515999
- Simulation of the Ni structure with isotropic and anisotropic energies: arXiv 2409.12999.
- Alt and Buchin, "Can we compute the similarity between surfaces?", arXiv cs/0703011.
- This repository: `docs/autoresearch/PLAN.md`, `findings_full_prod.md`, `docs/PORT_NOTES.md`.
