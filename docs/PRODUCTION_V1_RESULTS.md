# Results on the REAL Production DB v1 (validation only)

All numbers here were measured on the DGX Spark on the real Production DB v1 arrays (1000 structures × 30
patterns; 800 / 100 / 100 structures for train / val / test). **The test split has not been evaluated.** Every
number is a validation MAE of `strain_rms` (dimensionless; ×1e-6 where stated) unless another target is named, and
comes from the files listed in the last column. The detailed log, including refuted hypotheses, is `PROGRESS.md`
(sessions 3 and 4).

"Supported" means measured with either three seeds or cross-validation; "single seed" results are indications.

## 1. Reference baseline: the collaborator's Model C

| | val MAE ×1e-6 | source |
|---|---|---|
| Collaborator's checkpoint, evaluated here | 787 | `outputs/prod_v1/collab/ckpt_eval` |
| Collaborator's reported **test** MAE (their README; not re-measured here) | 752 | reported, not reproduced |
| Their protocol retrained (10 epochs, patience 4), 3 seeds | 716 / 722 / 616 | `outputs/prod_v1/collab/C_repro_s*` |
| Model C extended (same architecture; 40 epochs, patience 8), 3 seeds | 647 / 580 / 570 | `outputs/prod_v1/collab/C_ext40_s*` |

Model C, G and H all receive the same two inputs (reference pattern + measured pattern). Models that see only the
measured pattern (Model A, G perturbed-only) stay at the level of predicting the training mean (≈ 2300–2500).

## 2. Model ranking

Single validation split, 3 seeds (`outputs/prod_v1/summary/results.csv`, `outputs/prod_v1n/n1_*`, `n2_*`):

| model | params | seeds | mean |
|---|---|---|---|
| H, peak tokens + inter-peak attention | 417 k | 228 / 237 / 250 | 238 |
| G, raw windows, width 256 | – | 261 / 258 / 247 | 255 |
| H without attention | – | 259 / 266 / 265 | 263 |
| G, raw windows (base) | 81 k | 296 / 290 / 293 | 293 |
| D1 on frozen pretrained features, `local` layer | – | 320 / 318 / 308 | 315 |
| D1 on frozen pretrained features, `block9` | – | 518 / 534 / 513 | 522 |
| Model C extended | 538 k | 647 / 580 / 570 | 599 |

Structure-level 5-fold cross-validation over the 900 train+val structures (`outputs/prod_v1cv/`), pooled MAE:
H 251.8, G w256 259.7, H without attention 264.3, G base 301.0. Paired differences with structure-bootstrap 95 % CIs:
H − G w256 = −7.8 [−12.5, −2.9]; H − H no-attention = −12.4 [−16.0, −8.9]; G w256 − G base = −41.3 [−45.5, −37.2].

Supported conclusions:

* Small task-specific models trained from scratch on raw intensities beat every pretrained-backbone variant tested,
  and beat Model C by a factor ≈ 2.4.
* The pretrained transformer's deeper layers lose strain information (`local` 315 → `block9` 522); a randomly
  initialised backbone is better at `block9` (408–428) than the pretrained one. Strain augmentation during
  pretraining is *not* the cause (strain-augmented checkpoints are the better ones at `block9`).
* H is better than a wide G, but only by ≈ 3 % under cross-validation; the larger step is the capacity of G's
  per-window encoder (−14 %). The single validation split, reused for about 100 runs, overstated H's margin (7 %).
* Inter-peak attention matters mainly at exactly zero strain (129 vs 219) and H leads G at the largest strains.
* H is far more data-efficient: with 10 / 25 / 50 / 100 % of the training structures (seed 0) H reaches
  359 / 309 / 310 / 228, G base 961 / 525 / 359 / 296, Model C extended 2127 / 1063 / 911 / 647.

Not supported: that a ln(sin θ) axis helps G; that apparent-strain coordinates are what makes H work (plain 2θ
windows around each reflection: 245, inside H's seed range).

## 3. Dependence on the reference pattern

Source: `scripts/robustness_eval.py`; `outputs/prod_v1n/robustness_n{1,2,3,4a,5,6}/robustness.csv`. One corruption at
a time is applied to the validation inputs; labels are unchanged.

* **Some reference is required**, but not an ideal one. Replacing the ideal stick pattern by the structure's own
  zero-strain *measured-like* pattern gives G 280 and H 245 (single seed). Swapping in another structure's reference
  gives 4500–6700 for every model.
* **A mis-scaled reference lattice is the dominant limit and no architecture or augmentation removes it** for
  `strain_rms`: 0.1 % mis-scale → ≈ 550–600 for C, G and H alike, 0.5 % → ≈ 2800 (worse than the training mean). An
  isotropically mis-scaled reference is physically indistinguishable from isotropic strain.
* **The anisotropic part of the strain escapes this limit.** With `strain_rms² = strain_mean² + strain_dev²`
  (`DATA_FORMAT.md` §4), the whole sensitivity sits in `strain_mean`. An H trained on `strain_dev` alone with ±1 %
  reference mis-scale augmentation (3 seeds): clean 310 / 291 / 298; 0.5 % mis-scale 315 / 314 / 313; 1 % mis-scale
  349 / 359 / 376; 0.05° zero offset 318 / 315 / 327. The clean-trained equivalent is 280 / 277 / 297 clean and
  ≈ 1400 at 1 %. A wide G reaches the same invariance.
* Training `strain_dev` jointly with the isotropic targets under mis-scale augmentation fails (574): the
  unidentifiable targets dominate the loss.

## 4. Robustness to measurement defects

* Clean-trained models tolerate Gaussian noise up to 1 % of the maximum and realistic shot noise. A 2θ zero offset
  of 0.05° roughly doubles the `strain_rms` error; smooth background and missing or extra reference reflections are
  worse.
* All of these except lattice mis-scale are learnable by training-time augmentation. An H trained with all
  corruptions (single seed) stays within 279–320 for missing/extra reflections, intensity errors, 2 % noise, 10 %
  background, 0.05° zero offset and impurity peaks, where the clean-trained H ranges from 228 to 1409; the clean
  error rises from 228 to 279–301.
* For the anisotropic target alone (`strain_dev`, H, 3 seeds, 250 epochs, `outputs/prod_v1n/robustness_n8/`),
  training with all corruptions including ±1 % lattice mis-scale gives 316 / 318 / 334 clean against 275 / 261 / 268
  for the clean-trained model on the same schedule (≈ 20 % cost), and 351 / 343 / 375 at 0.5 % mis-scale,
  392 / 405 / 431 with 30 % of reference reflections missing and 335 / 377 / 377 under 10 % background, where the
  clean-trained model gives 645–677, 813–871 and 1527–2044. A 100-epoch schedule is too short for robust training
  (early stop at 415). Defects outside the augmentation ranges (reference jitter 0.05°, broadening 0.1) are not fixed.
* Augmenting a single factor makes a model more fragile to the others, and the model with the best clean
  validation MAE is not the most robust one. Selection for deployment should use a corrupted-validation suite.

## 5. Multi-parameter prediction (session 5; validation, seed 0 unless stated)

* **Redundant quantities** (`outputs/prod_v1n/n9_*`): in one H model with seven heads (rms, mean, dev, hydrostatic,
  three sorted axis strains) the directly predicted rms / mean / dev / hydrostatic (211 / 141 / 252 / 141) equal the
  values derived analytically from its sorted-strain heads (213 / 141 / 253 / 140). Single-target models give
  229 / 136 / 275 / 137. Sorted axis strains: 391.
* **Per-axis strains**: plain H cannot attribute strain to axes (2719 / 2804 / 2623, the mean-only predictor gives
  2750), in every crystal system.
* **Physics baseline** (`outputs/prod_v1/physics_refine/`, 80 of 100 validation structures, no learning, instrument
  profile calibrated on unstrained training patterns): rms 155, mean 99, dev 164, sorted axes 228, per-axis 312
  against the nearest symmetry-equivalent label; H on the same samples: rms 238, dev 285, sorted axes 429.
  0.35 s per sample on an idle GPU (`outputs/prod_v1/refine_timing_idle/full_20structures`, 540 samples; the 1.8 s
  in the run's own `results.json` was measured on a shared GPU); weakest on unstrained samples (rms 400).
* **Indexed-reflection H** (`outputs/prod_v1n/n11_*`, same 80 structures, symmetry-aware per-axis MAE): with
  sensitivities 734, without 2305, stick-token H with the symmetry-aware loss 2350.
* **Bragg least-squares readout** (`outputs/prod_v1n/n12_*`, same samples): 491 / 495 (two seeds) against 734 / 744
  for the pooled readout; 632 without the transformer layers. Derived rms 249 / 245, mean 133 / 130, dev 295 / 290,
  sorted axes 410 / 404. Sorted-axis error by largest axis strain (seed 0, physics baseline in brackets):
  unstrained 155 (342), up to 0.2 % 197 (243), 0.2–0.5 % 332 (217), 0.5–1 % 553 (220).
* **Learned initialiser + local refinement** (`outputs/prod_v1/physics_refine_seeded_lsq_s0{,_h4}/`): starting the
  refinement from the least-squares H estimate and skipping the coarse search gives per-axis 341 / 333 (median 186,
  full search 312 / 184), rms 161 / 153, at 0.034 / 0.042 s per pattern (0.35 s for the full search, idle GPU). 3.3 % of samples end in a
  worse optimum than the full search.
* **Why the seeded search fails** (`outputs/prod_v1/seeded_failures/`): all 78 failures are proposals further from
  the optimum than the local grids can travel (median 0.47 % against a reach of 0.27 %); none is a missed optimum
  within reach. 41 of 78 are triclinic. Independently, in all 101 samples where the full search is off by more than
  0.1 % its optimum scores higher than the label: the objective, not the search, limits it.
* **Adaptive fallback** (`outputs/prod_v1/refine_strategies/`, timings `outputs/prod_v1/refine_timing_idle/`):
  widening the search only when the local result ends at the edge of its box (4.1 % of samples) gives per-axis 299
  (±0.8 % search around the proposal) or 302 (global search), rms 138 / 137, at 0.042 / 0.047 s per pattern; the
  full search gives 312 and 155. Two proposal seeds as starts: 336; proposal plus four random starts: 330.
* **Six lattice-parameter ratios** (`outputs/prod_v1/cell_refine6/`, 400-sample subset; v1 has no angle change, so
  this is the cost of freeing the angles): axes only 279; all six free 307 (293 with a 3.7× larger search), angle
  ratios 219 (0.021°); with c known 191 over the three axes; with a and b known 86 (258 on c alone).
* **Robustness** (`outputs/prod_v1/propose_refine_bench/`, no model trained with corruptions; proposal / proposal
  + local on 2400 samples): clean 491 / 341; noise 2 % 642 / 384; background 10 % 1769 / 798; zero shift 0.02°
  659 / 556 and 0.05° 1210 / 1100; extra broadening 0.1° 1204 / 710; impurity 10 % 538 / 366. Full search on the
  400-sample subset: clean 275, noise 2 % 281, background 10 % 399, zero shift 0.02° 473 and 0.05° 1003, broadening
  0.1° 683, impurity 10 % 281. Proposal 0.2–0.5 ms per pattern (592 MB peak), seeded refinement 0.034 s (412 MB), full search 0.35 s (561 MB).
* **Fitted nuisance parameters** (`outputs/prod_v1/cell_refine6_nuisance/`, 400-sample subset, axis ratios refined,
  proposal computed on the corrupted pattern): zero shift 0.02° 502 without and 344 with a fitted zero shift; 0.05°
  1037 and 358; extra broadening 0.1° 637 without and 394 with a fitted width. On clean patterns the fitted zero
  shift costs 279 → 353 and scatters by ±0.017°.
* **Seed replicate of the 7-head model** (`outputs/prod_v1n/n13_*`): rms 211 / 211 / 210 against 229 / 229 / 229 for
  the rms-only model (seeds 0 / 1 / 2).
* **Window width** (`outputs/prod_v1n/n10_*`, sorted axes): half-width 0.4 % 558, 1 % 398, 2 % 413, 5 % 406.

## 6. Limits of these results

* Validation only; no confirmatory test evaluation has been run. Finalists have to be fixed in `PROGRESS.md` first.
* v1 patterns are noise-free simulations with axis-length strain only (no shear, no thermal expansion, no
  texture); the corruptions are simple models of real defects.
* Most ablations are single-seed, and seed-to-seed spread is ±10–20 ×1e-6.
