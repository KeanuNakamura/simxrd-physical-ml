# Readiness for Production DB v2: targets, identifiability, model compatibility

> **Superseded in part (2026-12-15).** A representative v2 subset has arrived; its format is in `DATA_FORMAT.md` §6 and the
> experiments are in `PROGRESS.md` Session 6. Items below marked "untested" or "relayed" describe the state before that.

Status 2026-12-09. **No v2 pattern and no v2 generator code is available to this project yet.** Everything here
is either (a) geometry computed on the real Production DB v1 reference structures, (b) an experiment on real v1
data used as an analogue, or (c) reasoning; each statement says which. Nothing here is a v2 result. Numbers come
from `outputs/v2_audit/summary.json`, `outputs/prod_v1/physics_refine/results.json` and `outputs/prod_v1n/n{9,10,11}_*`
(validation split, MAE ×1e-6 unless stated). Details and provenance: `PROGRESS.md` Session 5.

## 1. v2 generation parameters (as relayed by the generator's author; not verified against code or data)

| effect | specification | role for this project |
|---|---|---|
| axial stretch a, b, c | truncated Gaussian, σ = 0.03, bounds ±0.05 | **primary target** |
| six signed shear terms | magnitude / parametrisation not specified | **primary target** (up to symmetry, §3) |
| crystallite size | 8–50 nm | **primary target** (secondary priority; a material property) |
| microstrain broadening | not implemented | not a target; size is the only broadening source |
| thermal vibration | present | nuisance (changes intensities with angle) |
| preferred orientation | present | nuisance by default; a possible later target |
| background, noise | present | nuisance |
| 2θ zero shift | present | nuisance, **confounded with isotropic strain** (§4) |
| detector distance, slit and sample half-height | present | nuisance: peak asymmetry and low-angle shift (§4) |

Primary targets are properties of the material's state; nuisance parameters are properties of the measurement.
Recommendation: predict the primary targets; treat nuisance parameters as things to be *invariant to* (training
distribution, augmentation) and predict one only when (i) it is needed to de-bias a primary target and (ii) it is
identifiable. Zero shift and the axial-divergence parameters are the candidates for (i).

## 2. What a powder pattern can determine

* The pattern depends on the deformed cell only through its **metric tensor** G′ (six numbers: three lengths,
  three angles) plus the atomic content. The intended targets, six deformed/initial length and angle ratios, are a
  one-to-one reparametrisation of G′ given the reference; so are the right stretch tensor U and the
  Green–Lagrange tensor E = ½(FᵀF − I) expressed in the lattice frame.
* A **deformation gradient** F has nine components; its rotation part does not change the pattern. If the generator
  draws "three stretches + six signed shears" as a general 3×3 F, only six combinations are observable and the
  nine generator parameters must not be used as targets directly.
* Angle *ratios* α′/α are well defined but scale differently per structure (a 1° change is 1.1 % of 90° and 0.8 %
  of 120°); angle *differences* or the metric / strain tensor are better conditioned. To be agreed with the
  generator's author.
* `hydrostatic_strain` and the mean axis strain coincide to 8 ×1e-6 in v1 but differ at second order in strain;
  at ±5 % they are distinct quantities.

## 3. Crystal symmetry: labels are identifiable only up to the Laue-group orbit (geometry, v1 structures)

Two deformed cells related by a rotation of the reference crystal's Laue group give the same pattern. With labels
in a fixed axis order, the number of distinct six-ratio label vectors per pattern for a generic deformation is:

| cubic | hexagonal | tetragonal | trigonal | orthorhombic | monoclinic | triclinic |
|---|---|---|---|---|---|---|
| 22.1 | 11.1 | 7.3 | 5.3 | 4 | 2 | 1 |

(means over 746 structures; they vary with the Laue class, e.g. 24 or 12 for cubic.)

* Lengths: a, b, c interchangeable for cubic; a, b for tetragonal, hexagonal, trigonal; unambiguous otherwise.
* Angles: the sign of a change away from a symmetry-fixed angle is not identifiable (orthorhombic: any two of
  the three angle changes can flip sign together; monoclinic: the α and γ changes flip together).
* On v1 (axial only) the ambiguity alone puts a floor of ≈ 600 ×1e-6 on labelled per-axis MAE (cubic 2800).
* Consequence: use a symmetry-aware loss and metric (error to the nearest equivalent label; implemented as
  `data.reflections.symmetry_orbit` + `training.loss_symmetry=orbit_min`), or predict invariants. Measured on v1:
  the symmetry-aware loss lowers cubic per-axis error from 1358 to 576 (single seed).
* The orbit needs the reference structure's symmetry **in the cell setting of the stored lattices**. For v1, 154 of
  900 non-test structures could not be matched to the spglib-refined setting and are excluded from indexed work.

## 4. Instrument effects already visible in v1 (real v1, unstrained training patterns)

v1's perturbed peaks are asymmetric and displaced to low angle relative to the reference sticks: centroid −0.22° at
10–20°, −0.14° at 30–40°, ≈ 0 above 70°; FWHM 0.64° → 0.11° over the same range. Interpreted with a symmetric profile
this is an apparent tensile strain of 0.1–0.3 %. v1 uses one fixed instrument, so models absorb it; v2 varies the
instrument per sample, which turns it into a per-sample bias on the isotropic strain. Separately, earlier v1
experiments showed that a 2θ zero offset and a reference lattice mis-scale affect only the isotropic part.

## 5. Model H against v2 (geometry + v1 analogue)

| issue | evidence | status |
|---|---|---|
| window ±2 % vs strain ±5 % | 31 % of tracked reflections leave the window under the relayed axial distribution (geometry). v1 analogue (window 2.5× narrower than the strain range): +35 % error. | widen to ±5–6 %; on v1 a ±5 % window with the same 129 samples costs nothing |
| peak splitting | within-peak spread of symmetry-equivalent reflections: median 0.5 %, 95th pct 1.9 % in strain units (cubic median 2.4 %) (geometry) | needs one token per symmetry member (implemented) |
| peak crossing | the reflection nearest a reference position is from a different peak in 64 % of cases (v1: 30 %) (geometry) | local windows alone become ambiguous; token-to-token attention or a global branch needed; untested |
| size broadening | Scherrer FWHM at 8 nm is 2.5–5 % in strain units at 2θ = 20–40°, wider than the ±2 % window | window must cover the profile; untested |
| axis attribution | plain H cannot assign strain to axes at all (2700 vs 2750 for the mean-only predictor) | fixed in part by hkl sensitivities (734); physics baseline 312 |
| intensity changes (texture, thermal) | not testable on v1 | open |

H as built is not suitable for v2. The components that carry over are the strain-coordinate windows and the
token/attention design; they need indexed tokens with sensitivities, wider windows and symmetry-aware targets.
A local/global H+G hybrid and multi-scale windows are **not** justified by any result so far.

What v1 evidence does support is a *propose-then-refine* hybrid (real v1 validation, 2400 samples,
`outputs/prod_v1n/n12_*`, `outputs/prod_v1/physics_refine_seeded_lsq_s0/`): the indexed H with a Bragg least-squares
readout reaches 491–495 ×1e-6 per axis (two seeds) against 312 for the full refinement, and a refinement that starts
from its estimate and skips the coarse search reaches 341 at 0.034 s per pattern instead of 0.35 s (idle GPU; the 1.77 s first recorded for the full search was
measured while training jobs shared the GPU). With six cell
parameters an exhaustive coarse search is infeasible, so this is the likely shape of a v2 method; it has not been
tested with shear, size broadening or zero shift.

Later v1 findings that shape the v2 method (details and files in `docs/PRODUCTION_V1_RESULTS.md` §5):

* The seeded refinement fails only when the proposal is out of the local search's reach; detecting "the result ran
  into the edge of its box" and widening the search around the proposal removes most failures (299 against 312 for
  the full search, 0.042 s against 0.35 s per pattern). Random or two-seed multi-start is much less efficient.
* The refinement is parametrised directly in the six v2 target ratios, rejects impossible cells, and can hold known
  ratios fixed (`scripts/cell_refine6.py`). On v1 freeing the angles costs 5–10 % in axis error. Accuracy on cells
  whose angles actually change is **untested**: v1 has none.
* Nuisance parameters are not optional: a 0.02° zero shift costs the strain-only refinement +72 %, 0.05° makes every
  method useless, and 10 % background or 0.1° extra broadening hurt all methods. For v2 the forward model has to
  carry zero shift, a profile width (crystallite size) and a background as fitted nuisance parameters.
  Fitting a zero shift and a Gaussian width in the refinement already removes those two failures on corrupted v1
  patterns (0.05° shift: 1037 → 358; 0.1° broadening: 637 → 394), but a free zero shift costs 26 % on clean
  patterns because it is partly degenerate with strain: when the instrument's zero shift is known it should be
  held fixed, not fitted.
* The least-squares readout's own covariance is a weak uncertainty estimate (rank correlation with the error 0.39;
  3σ coverage 92 %); disagreement between two proposal seeds is better (0.54).

## 6. Baselines for v2

`scripts/physics_lattice_refine.py` (indexed whole-pattern refinement, grid search) is the interpretable reference
on v1: rms 155, mean 99, dev 164, per-axis 312 (symmetry-aware), 0.35 s per sample on an idle GPU (1.8 s when first measured on a shared GPU). It does not scale to v2 as is
(six parameters over ±5 %, per-sample instrument profile, size broadening); a gradient-based refinement started
from a network's prediction is the natural v2 form.

## 7. What is needed to build a v2-compatible development benchmark

1. The generator script and its configuration (or ≈ 1000 representative samples with every label).
2. The shear parametrisation and range, and whether deformation is drawn as F or as cell parameters.
3. The cell setting of the stored lattices (conventional / primitive / as-downloaded), so Miller indices and
   symmetry operations match the labels.
4. The exact definition of the six ratio targets.
5. Whether per-sample instrument parameters are stored as labels.
Until then no approximate simulation is presented as v2 data.
