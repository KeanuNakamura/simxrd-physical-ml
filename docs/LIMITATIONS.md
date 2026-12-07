# Limitations (read before citing any number from this repository)

## What was not available in the development environment

* **No GPU, no DGX access.** No CUDA run, throughput or memory figure was measured on DGX Spark or any GPU.
  CUDA-specific tests are marked `cuda` and were skipped. `setup_env.sh` targets the PyTorch CUDA 13.0
  aarch64 wheels, but installing them on GB10 was not tested.
* **No Production DB arrays.** Only the Production DB v1 metadata CSVs and manifest were available
  (`references/production_db_v1_metadata/`). Schema handling, split logic, label definitions and the
  pretraining-overlap audit were verified against them. **No model was trained or evaluated on Production DB
  v1 or v2**, and no Production performance is claimed.
* **No collaborator checkpoint.** Model C's code is present and wrapped exactly, but its trained weights are
  not. The checkpoint is listed in the collaborator's README as
  `model_baseline/runs/model_c_production_v1/best_model.pt`, but it was never committed: the repository's
  initial `.gitignore` excludes `runs/` and `*.pt`. Its reported test MAE (0.000752) is quoted from the
  collaborator's README and was not reproduced.
* **Wavelength and line profile of the Production DBs are unconfirmed.** Every adapter assumes the
  pretraining wavelength (1.54184 Å) unless configured otherwise.
* **COD was unreachable**, so synthetic structures come from 14 pymatgen-bundled Materials Project
  structures, 24 literature prototypes and 2 labelled fictitious cells.

## Synthetic development data

* It is small (40 structures; 24/8/8 train/val/test, 41 patterns each), so CIs are wide and model ranking
  among close competitors is not reliable.
* It is clean: no background, no noise, no texture, a single Caglioti set plus 10 nm Scherrer broadening,
  and exact zero-strain patterns identical to their reference. Physical baselines are therefore favoured.
  Their advantage may shrink on noisier or more diverse data.
* Peak intensities come from pymatgen at 1.54184 Å with a Gaussian profile. The production simulator
  ("pysimxrd") may differ in profile shape, LP factors and normalization.
* Its strain distribution (modes, ≤ 1 % RMS, 50 % below 0.2 %) was designed to resemble Production DB v1's
  `rms_group`s, but it is not the same distribution.

## Methodological

* **Pretraining overlap.** 60 % of the Production DB v1 test structures were in the default checkpoint's
  training set. Results must be stratified by membership (`EXPERIMENT_PROTOCOL.md` §5) before any claim of
  transfer.
* **Layer choice from validation.** The block-9 readout was chosen on validation probes. That is legitimate
  model selection, but validation numbers for block-9 models are optimistically biased. Only the
  confirmatory test evaluation is unbiased.
* **strain_rms is a summary statistic.** Different anisotropic strains share one value, and the axis
  strains are invariant to the sign pattern under RMS. Targets beyond it (tensor, size, microstrain,
  texture) are supported by the target system but not yet exercised on data that contains them.
* **Interpolation.** G-A/B/C resample to 0.01° by linear interpolation. This adds no information, and the
  fold in G-D makes the equivalence exact. The pretrained model never saw 0.02°-sampled detail, so the
  effect of coarser sampling on peak-shape features is an empirical question (four-grid study).
* **Probabilistic heads** assume Gaussian errors in model space; calibration is measured, not guaranteed.
* **Physical features** assume the reference and perturbed patterns share the angular grid and wavelength.
  Peak matching can fail for heavily overlapped peaks; such peaks are dropped, not guessed.

## Engineering

* Production DB v2's file layout is unknown. A sharded reader is planned, not implemented
  (`SCALABILITY.md` §3).
* The feature cache stores full token layers. At v2 scale this is ≈ 635 GB per fp16 layer and is not
  recommended (`SCALABILITY.md` §2).
* `scripts/profile.py` is named like the stdlib `profile` module (a required filename). Every script removes
  `scripts/` from `sys.path` to avoid shadowing it (regression-tested). Keep that line in new scripts.
