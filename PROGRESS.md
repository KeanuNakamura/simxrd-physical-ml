# PROGRESS: SimXRD Physical ML

Living status file. Update after every milestone so work can be resumed after an interruption.
Legend: `[x]` done and tested · `[~]` partially done · `[ ]` pending · `[!]` blocked (reason given)

## Session context (2026-12-07, Claude Code cloud session; branch `claude/stoic-planck-mvufpp`)

* Hardware: 4 vCPU x86_64, 15 GB RAM, **no GPU**, ~60 GB disk. Python 3.12 venv via `uv`.
  `download.pytorch.org` was blocked, so torch 2.15.0 (CUDA 13.2 build) came from PyPI and runs on CPU here.
* Upstream `atomicarchitects/bispectrum-xrd-ml` pinned at `54348893752c14f2a05924ba4bbfd7f26f50a534`.
* Zenodo 24091709 `main.tar` downloaded; all 8 dense variants extracted and verified.
* Production DB v1 **arrays not available** (metadata CSVs + manifest only). Collaborator Model C
  checkpoint uploaded to `main` later the same day (`bb08bc4`), then strict-load verified (see blockers). COD blocked. No DGX access.

## Session 2 context (2026-12-08, DGX Spark; branch `claude/stoic-planck-mvufpp`)

* Hardware: NVIDIA GB10 (sm_121, 130 GB unified memory), 20 ARM cores, 121 GB RAM; torch 2.14.1+cu130.
* **Production DB v1 arrays are NOT on this machine** (not in this account, no shared mount; other users' home
  directories were deliberately not searched). Work therefore uses a *surrogate* (below), always labelled so.
* All 8 Zenodo checkpoints downloaded and SHA256-verified. Collaborator Model C checkpoint extracted from
  `origin/main` to `checkpoints/collab_model_c/` (SHA256 `fd189655…` matches the pin).

### Session 2 findings (evidence in `outputs/`, scripts in `scripts/`)
1. **The data layer was never committed.** `.gitignore`'s unanchored `data/` excluded `src/simxrd_ml/data/` and
   `configs/data/`; every import failed on a fresh checkout. Rules are now anchored (`/data/`), and the package
   was reconstructed from the interfaces, tests and docs (80 tests pass). The 40-structure synthetic set is a
   best-effort reconstruction, so `docs/PRELIMINARY_RESULTS.md` numbers are no longer reproducible bit-for-bit.
2. **Upstream equivalence on aarch64**: our encoder equals upstream bit-exactly in float64; in fp32 the 4e-6
   relative difference equals upstream's own batch-size dependence (test updated). **bf16 autocast is not
   accurate here** (16 % relative error on pooled features, random inputs): use fp32 for backbone features.
3. **Structures**: all 1000 v1 structures fetched from the public MP S3 bucket and verified (natoms exact,
   volume ≤1e-7 rel.): 989 from release 2023-11-01, 11 from 2022-10-28 (`data/production_v1_structures/`).
4. **The Production generator was identified from the collaborator's demo figures** (3 real v1 test patterns,
   digitized; `scripts/calibrate_surrogate.py`, `outputs/surrogate_v1/`):
   * ideal channel = pymatgen `XRDCalculator()` sticks (1.54184 Å) on the nearest 0.02° bin, max 100: matches
     the real figure peak for peak (heights within ~0.2 %).
   * perturbed channel = pysimxrd **1.0.0 WPEM** path, zero_shift 0, grain 20 Å, no background/noise:
     MSE 0.91 vs 4.19 (pysimxrd matgen path) vs 2.6 (WPEM of pysimxrd 0.1.2) vs 13.5 (WPEM default
     zero_shift 0.1). Strains are applied to a, b, c in order (other permutations MSE ≥ 6.3).
   * wavelength: 1.54184 Å for both channels (Kα1 1.5406 rejected).
5. **Label observability (hypothesis, from WPEM's code):** WPEM's d-spacing formula depends on the undeformed
   crystal system: cubic sees only ε_a, hexagonal/tetragonal ε_a and ε_c, trigonal (rhombohedral formula, hexagonal
   setting) only ε_a. 44 % of samples therefore carry strain components that are invisible in the pattern but
   enter `strain_rms`. Oracle floor given the visible strains exactly: **val MAE 0.00040, RMSE 0.00085**
   (Model C real val: 0.000787 / 0.00103). `scripts/observability_floor.py`, `outputs/observability/floor.json`.
   To be verified with the collaborator checkpoint on the surrogate (per-crystal-system errors).

### Session 2 pre-registered plan (written 2026-12-08 07:40 KST, before any model was trained on a surrogate)
Datasets: **S-W** = `data/surrogate_v1_wpem` (primary; pysimxrd 1.0.0 WPEM, best fit to real patterns),
**S-M** = `data/surrogate_v1_matgen` (robustness; pysimxrd matgen path). Same structures/strain plan/splits as v1.
Metrics: validation MAE (overall; comparable to Model C's reporting), plus MAE on the fully observable subset
(orthorhombic/monoclinic/triclinic; "full") and on the partially observable subset ("partial"), structure-level
bootstrap CIs, paired differences vs Model C. Selection uses validation only.
* **A Fidelity.** Collaborator checkpoint (trained on REAL v1) zero-shot on S-W and S-M validation. S-W is called
  faithful if its val MAE is within ±30 % of the real 0.000787 and closer than S-M's. Per-system errors vs the
  observability floor test the invisible-strain hypothesis (prediction: cubic/trigonal errors ≈ 0.0011–0.0013).
* **B Reproduction.** Collaborator's unmodified training script on S-W (CPU, seed 20261102, 10 epochs); same
  protocol for Model A. Compare curves with their history.csv and the A-vs-C gap with their README.
* **C Baselines.** Train mean, observability oracle (floor), physics ridge features.
* **D Pretrained transformer.** Frozen layer probes (pretrained vs random init; raw-stick vs Caglioti-rendered
  ideal channel); token models D1/D2 on the best layer; fine-tuning (last4, full) of the best frozen setup.
* **E Matched-budget CNNs.** Model C trained longer (40 epochs, early stopping on val) and the independent
  paired CNN, so that architecture is not confounded with Model C's 10-epoch cap.
* **F Data efficiency.** 10 % / 25 % / 100 % of training structures for the best CNN and best transformer.
* **G Confirmatory test.** Only the finalists named here before running it, once, on S-W test.

## Milestones

### M0 Foundation
- [x] Repository inspection; collaborator files moved unchanged (`git mv`) to `references/`.
- [x] `pyproject.toml` (src layout, extras `sim`, `dev`; pytest markers), `.gitignore`, `CLAUDE.md`.

### M1 Upstream + checkpoints
- [x] Pinned upstream fetcher (commit + SHA256 of `training/model.py`, `LICENSE`), import shim.
- [x] Checkpoint registry (8 variants), MD5 of `main.tar`, pinned SHA256 of `SHA256SUMS`, per-file SHA256,
      safe extraction, offline loading, strict state dicts.
- [x] Independent verification: `scripts/inspect_checkpoint.py --variants all` gives a bit-exact upstream
      forward for all 8 variants plus parameter counts, epochs, Adam-moment coverage and z-scores
      (`docs/RESEARCH_BACKGROUND.md` §3).

### M2 Encoder
- [x] `PretrainedXRDEncoder`: all layers, random init, trainability presets (inactive modules and the
      fixed PE are never trainable), frozen ⇒ eval, parameter groups, gradient checkpointing.

### M3 Preprocessing + grid adaptation (priority after the 2026-12 research update)
- [x] Grids, linear/PCHIP resampling, coverage, nonfinite policy, wavelength via d-spacing, torch batching.
- [x] G-A full grid, G-B observed range, G-C coverage mask (+ missing embedding), G-D native folded
      tokenizer (+ non-overlap, random-init control), G-D0 naive control, G-E general window sampler.
- [x] Equivalence tests: G-A = upstream on resampled input; G-C(min_cov=1) = G-B; G-D fold = G-B.

### M4 Data
- [x] Labels: axis strains, RMS, hydrostatic, canonical Green–Lagrange tensor; Bragg relations.
- [x] Paired loader (root or `merged/`, mmap, split normalization and agreement, mapping via `ideal_xrd_row`).
- [x] Validation and audits: shapes, finiteness, label recompute, duplicates, **pretraining overlap**.
- [x] Target specs (scale, constraint, range, masks). Synthetic generator (40 structures, 7 systems, modes,
      multi-grid rendering) + lattice-only fixture. Four-grid study data generated (`data/grid_study/`).
- [x] Block-shuffle sampler for large memory maps.
- [ ] Sharded reader for Production DB v2 (format unknown).

### M5 Models
- [x] A, B, C, D1, D2 (banded), D3, E, F, G, independent paired CNN, collaborator Model A/C (exact classes).
- [x] Deterministic and Gaussian heads; multi-target.

### M6 Training / evaluation
- [x] Trainer: parameter groups, warmup+cosine, clipping, accumulation, bf16 autocast, validation-only early
      stopping, atomic checkpoints, **exact resume** (tested), `run.stop_after_epochs`, gated test evaluation.
- [x] Metrics: bands, exact zero, per group, structure-macro, cluster bootstrap, paired differences,
      calibration.
- [x] Feature cache (provenance key, resumable, refuses trainable backbones; cached == uncached, tested).

### M7 Physical baselines
- [x] Constants, Bragg-warp scan, regional scan, peak matching, Bragg fit, ridge on 23 features.

### M8 Experiments (CPU smoke only; synthetic data)
- [x] Physical baselines on the production-like synthetic grid.
- [x] Layer-wise sensitivity + per-layer probes (pretrained vs random; G-A, G-B, G-D0).
- [x] Smoke matrix `configs/experiments/matrix_cpu_smoke.yaml`: all 24 runs finished (baselines, grid,
      init, arch, gridtok groups); results and interpretation in `docs/PRELIMINARY_RESULTS.md`.
- [x] Extra layer probes for G-C (0.5) and G-D non-overlap (`outputs/smoke/layerwise_extra/`).
- [ ] Four-grid study at scale (DGX).

### M9 DGX deployment
- [x] `setup_env.sh`, `doctor.py`, `profile.py`, DGX training config, production and grid-study matrices.
- [!] Not executed on DGX/GPU: no access from this environment.

### M10 Docs + CI + review
- [x] Docs in `docs/`, README, CLAUDE.md; CPU GitHub Actions workflow (lint + tests without weights).
- [x] Final review (lint, tests, no tracked binaries/credentials).

## Decisions and evidence

| date | decision | evidence |
|---|---|---|
| 2026-12-07 | Default token readout for paired models: **block 9** (D1/D2) | validation linear probes on synthetic data: block 3–10 R² ≈ 0.93–0.95 vs pooled 0.18 (`outputs/smoke/layerwise/summary.csv`). Re-check on Production DB v1 |
| 2026-12-07 | Pooled-only model A is a reference, not a candidate | A ≈ train-mean predictor on the smoke set for every grid method |
| 2026-12-07 | Grid method default for production configs: **G-B** (no fill values; exact physical tokens). Pending the GRID group on v1 | equivalences proven; with D1 at block 9 all grid methods incl. the G-D0 control are within ±0.00002 MAE, every paired CI spans 0 (synthetic) |
| 2026-12-07 | Pin the uploaded Model C checkpoint by SHA256 `fd189655f72d…` and require a strict load | collaborator classes load it with no missing or unexpected keys; epoch 9 matches the README |
| 2026-12-07 | Keep model G (raw windows) and ridge_physics as mandatory references in every v1 comparison | synthetic: G vs D1-block9 inconclusive (+0.000150 [−0.000035, +0.000353]); ridge beats every learned model |

## Test-split evaluations performed

None. (No confirmatory test evaluation has been run on any dataset.)

## Outstanding blockers

* Production DB v1/v2 arrays: transferred to the DGX separately; not available here.
* Collaborator Model C: the checkpoint is on `main` (`bb08bc4`, `model_cnn/model_baseline/runs/model_c_production_v1/best_model.pt`). It is SHA256-pinned in `collab_model_c_eval.yaml` and loads strictly (537,553 params, epoch 9; its metadata gives val MAE 0.000787). It cannot be evaluated until the Production DB v1 arrays are available (DGX). Note that it is a weight file tracked in git, against the repository rule; decide whether to keep it there.
* GPU/DGX: all CUDA paths implemented and unit-tested on CPU where possible, **never executed on a GPU**.
* Production wavelength / line profile: unconfirmed (adapters assume 1.54184 Å).

### Session 2 result A1 (2026-12-08 08:15 KST): S-M fails the fidelity gate
Collaborator Model C checkpoint (SHA256-pinned, trained on REAL v1), zero-shot on S-M (`data/surrogate_v1_matgen`)
validation: MAE 0.001434 [CI 0.001351, 0.001528], RMSE 0.001753, vs 0.000787 on real v1 validation (+82 %; gate
was ±30 %). Errors are largest at zero / very-low strain (0.00244 / 0.00202): the matgen peak profile differs
from what the checkpoint saw, and it reads the difference as strain. No cubic/trigonal excess (cubic 0.00103),
consistent with the matgen path seeing all axes. Files: `outputs/collab/ckpt_zero_shot_matgen/`,
`outputs/compare/zero_shot_matgen.json`. S-W (WPEM) generation running (~3 h, 17 workers; one pysimxrd crash
now falls back per structure and is flagged in structures.csv).

### Session 2 investigation (2026-12-08 08:40 KST): Production DB v1 arrays are not on GitHub
Asked to recover v1 from `github.com/KeanuNakamura/simxrd-physical-ml/tree/main/SimXRD_dataset_v1`. Verified facts:
* Branch `claude/stoic-planck-mvufpp`, remote `origin` = that repo; merge-base with origin/main = ecf5498. origin/main
  is 1 commit ahead (bb08bc4: the Model C checkpoint, already extracted and SHA256-pinned). Fetched; nothing newer.
* `SimXRD_dataset_v1/` on origin/main (GitHub contents API agrees) holds 6 files only: `merge_manifest.json`,
  `samples.csv`, `strain_plan_1000x30_v1.csv` (byte-identical to samples.csv), `structures.csv`,
  `selected_1000_split_v1.csv`, `selected_1000_candidates_v1.csv`. All 6 are byte-identical to
  `references/production_db_v1_metadata/` (commit 054a87a moved them there). samples.csv SHA256 = the manifest's
  `sampling_plan_sha256`; selected_1000_split_v1.csv = `selection_sha256`.
* **Missing: the 4 arrays the manifest lists**: `ideal_xrd.npy` (1000×3500 f64, 28,000,128 B),
  `perturbed_xrd.npy` (30000×3500 f64, 840,000,128 B), `lattice_before.npy`, `lattice_after.npy`. They are in no
  commit of any branch, no Git-LFS (no .gitattributes, no pointer files, git-lfs not even needed), and the repo
  has no releases. They were never uploaded: perturbed_xrd.npy exceeds GitHub's 100 MB per-file limit (and the
  web uploader's 25 MB limit, as does ideal_xrd.npy), so it cannot live in plain git.
* Metadata validated: 30,000 rows, xrd_row 0..29999 unique, 1000 structures × 30, splits 800/100/100 structures
  (24000/3000/3000 samples), one split per structure, unique mp_ids, strain_rms == rms(a,b,c) exactly.
* No copy on this machine's accessible storage (own home, /data, /mnt, /scratch, /raid, /srv, /opt).
* Validator hardened: `arrays_are_data` (rejects LFS pointers / truncated / non-NumPy files) and, for
  `--profile production_v1`, `production_v1_metadata_identity` (CSV SHA256s must equal the published metadata).
  The S-M surrogate correctly FAILS the identity check.
Decision: surrogate training stays paused; S-W generation continues (CPU only, own processes) because a real-vs-
S-W pattern comparison is the direct test of the simulator/observability hypotheses once real arrays exist.

Runbook once the arrays are on disk (e.g. rsync to `~/data/SimXRD_dataset_v1/`, outside the repo):
```bash
export SIMXRD_PRODUCTION_V1_ROOT=~/data/SimXRD_dataset_v1
python scripts/validate_dataset.py --root $SIMXRD_PRODUCTION_V1_ROOT --profile production_v1
python scripts/train_collab_cnn.py --root $SIMXRD_PRODUCTION_V1_ROOT --kind C --eval-only \
    --checkpoint checkpoints/collab_model_c/best_model.pt --out outputs/prod_v1/collab/ckpt_eval   # expect val MAE 0.000787
python scripts/train_collab_cnn.py --root $SIMXRD_PRODUCTION_V1_ROOT --kind C --out outputs/prod_v1/collab/c_repro  # CPU, their protocol
```

### Session 2 REVISED pre-registered plan for REAL Production DB v1 (written 2026-12-08 09:00 KST, before the real arrays arrived)
Supersedes the surrogate plan for everything that real data can answer; surrogate results stay labelled as such.
* **R0 Identity.** `validate_dataset.py --profile production_v1` must pass (incl. metadata identity, no LFS
  pointers). Collaborator checkpoint eval on real val must give MAE 0.000787 (their epoch 9) to ±1e-6; this
  verifies data identity and our evaluation path at once.
* **R1 Hypothesis tests on real data** (`compare_real_vs_surrogate.py`): ideal channel == pymatgen sticks?
  perturbed real vs S-W/S-M similarity; observability: LOO R² gain of all-3 strains over WPEM-visible strains,
  per crystal system. Prediction if WPEM is the generator: gain ≈ 0 for cubic/trigonal, > 0 for none of the
  partial systems; matgen self-test gave gains 0.11–0.26.
* **R2 Model C reproduction**: their script/protocol (Adam 1e-4, bs 32, MSE×100, 10 epochs, patience 4) on GPU
  with seeds 20261102, 0, 1. Reproduced if the seed-mean val MAE is within the seed spread of 0.000787.
  Model A the same (their reported test gap A/C ≈ 3.1x; check on val).
* **R3 Comparable-budget comparison** (all on real v1, same splits, selection on validation MAE, ≤40 epochs,
  early stopping, 3 seeds for finalists, fp32): Model C extended; transformer frozen layer probe (pretrained vs
  random init); D1 frozen block9 (G-B); fine-tuned last4 and full; ideal channel sticks vs Caglioti-rendered.
  Metrics: val MAE/RMSE overall and full/partial-visibility subsets, structure-bootstrap CIs, paired differences
  vs Model C, transformer results split by pretraining membership.
* **R4 Confirmatory test**: once, finalists named here beforehand.

## Session 3 (2026-12-08, DGX Spark): REAL Production DB v1 arrays arrived

Location: `SimXRD_dataset_v1/` in the working tree (843 MB; git-ignored, read in place via mmap).
`export SIMXRD_PRODUCTION_V1_ROOT=$PWD/SimXRD_dataset_v1`. Everything below is **production data, validation
split only**. Outputs under `outputs/prod_v1/`.

### R0 Identity: PASS
* `validate_dataset.py --profile production_v1`: all checks ok (arrays complete, shapes, finite, labels recomputed
  from lattices, split disjointness, metadata byte-identical to the published CSVs). `outputs/validation/SimXRD_dataset_v1.json`.
* Collaborator Model C checkpoint (SHA256-pinned) on real val: **MAE 0.00078682**, RMSE 0.0010338 (their metadata:
  0.000787). Data identity and our evaluation path are verified. `outputs/prod_v1/collab/ckpt_eval/`.

### R1 Hypothesis tests on real data (`outputs/prod_v1/real_vs_surrogate/`)
* **Ideal channel = pymatgen sticks on the nearest 0.02° bin: confirmed** up to float noise for ~90 % of structures
  (median max-abs diff 2e-8 on a 0–100 scale; all cosines ≥ 0.9994; 10 % differ by > 7e-4, worst case one extra
  peak). The script's `ideal_rows_within_1e-9 = 170` uses too strict a tolerance; read it with this note.
* **WPEM invisible-strain hypothesis: REFUTED.** Leave-one-out R² gain of all three axis strains over the
  WPEM-visible ones on real patterns: cubic +0.118, trigonal +0.195, hexagonal +0.076, tetragonal +0.069 (prediction
  was ≈ 0). All axis strains are visible in real v1 for every crystal system. The "observability floor"
  (session 2, finding 5) does **not** apply to real data and must not be quoted.
* **Neither surrogate is faithful.** Real vs S-M perturbed: median cosine 0.958, none > 0.999. Real vs partial S-W
  (221 structures generated before the job was stopped): cosine 0.99 for monoclinic/orthorhombic but 0.20–0.27 for
  cubic/hexagonal/trigonal (`partial_sw_vs_real.csv`). The S-W generation job (own process) was stopped at
  223/1000 structures; `data/surrogate_v1_wpem/chunks/` is incomplete. Surrogate plan A–G is **closed**; session-2
  surrogate numbers are superseded by real-data results.

### R2 Collaborator reproduction on real v1 (their script/protocol, GPU; `outputs/prod_v1/collab/`)
| run | best epoch | val MAE | val RMSE |
|---|---|---|---|
| their checkpoint | 9 | 0.000787 | 0.001034 |
| C seed 20261102 / 0 / 1 (10 epochs) | 9 / 10 / 10 | 0.000716 / 0.000722 / 0.000616 | 0.000957 / 0.000950 / 0.000826 |
| A seed 20261102 / 0 / 1 | 1 / 1 / 1 | 0.002398 / 0.002416 / 0.002387 | 0.00282 / 0.00279 / 0.00276 |
| C extended, 40 epochs, patience 8, seeds 0 / 1 / 2 | - | 0.000647 / 0.000580 / 0.000570 | - |
Model C seed mean 0.000685 (range 0.000616–0.000722): the published 0.000787 lies just above our seed range, so the
reproduction is slightly *better* than theirs (same seed is not bit-identical across CPU/GPU). Model A never
improves after epoch 1 (≈ train-mean level); A/C val MAE ratio ≈ 3.5 (their test ratio ≈ 3.1). Model C is still
improving at epoch 10; the 10-epoch cap understates it, and **the bar for R3 is C extended: mean 0.000599**.

### R3 in progress
* Frozen linear layer probes on real v1 (3000 train / 3000 val pairs, pretrained G-B): **accuracy falls with depth**
  — local 0.00107 (R² 0.76), tokenizer 0.00132, block1 0.00143, block3 0.00174, block9 0.00229 (R² 0.08), pooled
  0.00251 (R² ≈ 0). This contradicts the synthetic-data decision "block 9" (2026-12-07). `outputs/prod_v1/layerwise/`.
* **Session interruption (2026-12-08 ~10:55 KST):** the SSH session dropped. The G1/G2 matrix runner (nohup)
  survived; the R3 runner died inside `r3_D1_ft_last4` (epoch 6 of ≤40, `checkpoint_last.pt` intact). Resume on GPU
  then failed with `TypeError: RNG state must be a torch.ByteTensor`: `torch.load(map_location=cuda)` moved the
  saved CPU generator state to the GPU. Fixed in `training/trainer.py` (`.cpu()` on restore; the CUDA generator
  state is now saved and restored too). `r3_D1_ft_last4` is resumed from epoch 6; because its pre-fix checkpoint
  holds no CUDA RNG state, that one run is not bit-identical to an uninterrupted run (dropout draws differ).
  Runners are now started with `setsid nohup` so they outlive the terminal.
* Interim R3 table (REAL v1, validation, seed 0 unless noted; `outputs/prod_v1/summary/results.csv`). Bar: Model C
  extended, seed mean 0.000599.

  | run | val MAE [95 % structure-bootstrap CI] | R² |
  |---|---|---|
  | D1 frozen, pretrained, `local` | 0.000320 [0.000300, 0.000343] | 0.972 |
  | D1 frozen, pretrained, `tokenizer` | 0.000326 [0.000303, 0.000353] | 0.970 |
  | D1 frozen, pretrained, `block1` / `block3` / `block6` | 0.000350 / 0.000366 / 0.000422 | 0.968 / 0.966 / 0.956 |
  | D1 frozen, pretrained, `block9` (seeds 0/1/2) | 0.000518 / 0.000534 / 0.000513 | 0.937 / 0.933 / 0.937 |
  | D1 frozen, **random init**, `block9` (seeds 0/1/2) | 0.000428 / 0.000414 / 0.000408 | 0.956 / 0.958 / 0.959 |
  | D1 frozen, random init, `local` / `block1` | 0.000416 / 0.000440 | 0.958 / 0.955 |
  | ridge_physics (23 features) | 0.000736 [0.000699, 0.000776] | 0.878 |
  | A pooled, pretrained (3 seeds) / random (2 of 3 seeds so far) | 0.00251–0.00252 / 0.00241–0.00243 | ≈ 0 |
  | train-mean | 0.002498 | 0 |

  Reading (validation only, exploratory layer selection): (1) every frozen token-readout D1 beats ridge_physics
  and the shallow ones beat Model C extended by ~45 %; (2) accuracy falls monotonically with depth, as in the
  linear probes; (3) pretraining helps at the shallow layers (local 0.000320 vs random 0.000416) but **hurts at
  block9** (0.000522 vs random 0.000417, all 3 seeds); (4) pooled readout A stays at train-mean level on real data
  too. Pending: `g2_G_raw` (3 seeds), `r3_D1_ft_last4` (resumed), `r3_D1_ft_full`, `r3_paired_cnn`.
* G1/G2 matrix finished (2026-12-08 ~11:15 KST, all 16 runs rc 0). New rows (REAL v1, validation, from each run's
  `history.csv` best epoch): **G raw windows, no backbone: 0.000307 / 0.000295 / 0.000305** (seeds 0/1/2, two of
  three still improving at epoch 40); A pooled random seed 2: 0.002448. The backbone-free raw-window model G
  matches or beats the best frozen pretrained readout (D1 `local`, 0.000320, 1 seed): on real v1 there is so far
  **no evidence that the pretrained encoder adds anything over raw physical windows**. Paired CIs pending
  (`summarize_results.py` after R3 finishes).

### R3 complete (2026-12-08 12:57 KST): REAL v1, validation only, no test evaluation
All R3 runs finished (rc 0; `r3_D1_ft_last4` resumed from epoch 6 with the fixed trainer, which also verifies the
GPU resume path). Files: `outputs/prod_v1/summary/{results.csv, paired_vs_g2_G_raw_s1.csv, paired_vs_modelC_ext.json}`.

| run | val MAE [95 % CI] | Δ vs Model C ext. s2 (best C seed) [CI] |
|---|---|---|
| **G raw windows, no backbone** (s0/s1/s2) | 0.000307 / 0.000295 / 0.000305 | −0.000263 / −0.000275 / −0.000265, all CIs < 0 |
| D1 frozen pretrained `local` | 0.000320 [0.000301, 0.000343] | −0.000250 [−0.000284, −0.000216] |
| D1 frozen pretrained `tokenizer` | 0.000326 [0.000303, 0.000355] | −0.000244 [−0.000278, −0.000209] |
| D1 block9 **full fine-tune** (early stop, 18 epochs) | 0.000355 [0.000331, 0.000385] | −0.000215 [−0.000253, −0.000177] |
| D1 frozen random-init block9 (s0) | 0.000428 [0.000401, 0.000461] | −0.000142 [−0.000178, −0.000106] |
| D1 block9 fine-tune last4 (early stop, 24 epochs) | 0.000493 [0.000459, 0.000535] | −0.000077 [−0.000117, −0.000034] |
| D1 frozen pretrained block9 (s0) | 0.000518 [0.000477, 0.000567] | −0.000052 [−0.000103, +0.0000001] |
| Model C extended (s2 / s1 / s0) | 0.000570 / 0.000580 / 0.000647 | reference |
| paired_cnn (ours, same budget) | 0.000720 [0.000671, 0.000773] | +0.000150 [+0.000108, +0.000193] |
| ridge_physics | 0.000736 [0.000699, 0.000776] | +0.000166 [+0.000123, +0.000212] |

Paired vs G raw s1: D1 `local` +0.000025 [+0.000010, +0.000041], `tokenizer` +0.000031 [+0.000016, +0.000048],
full fine-tune +0.000061 [+0.000040, +0.000083] — all worse than raw windows; the G seed-to-seed differences are
+0.000010 / +0.000013 (CIs touch 0), so the `local` gap is about twice the G seed spread and D1 `local` has 1 seed.

Conclusions (validation, exploratory where noted):
1. Model C is beaten by a wide margin (~47 %) by token-level readouts; the collaborator CNN is not the ceiling.
2. **The pretrained encoder does not help on real v1.** Best pretrained variant (frozen `local`) is slightly but
   significantly worse than the backbone-free raw-window model G; deeper layers are worse; full fine-tuning
   (10.8 M trainable) recovers only to 0.000355; last4 fine-tuning barely improves on frozen block9.
3. Deep pretrained features are worse than random-init features at block9 (3 seeds).
4. Not yet run from the R3 list: ideal channel sticks vs Caglioti-rendered; 3 seeds for D1 `local`/`tokenizer`
   and the fine-tunes; breakdown by pretraining membership; matrix groups g3–g7 and grid.
5. R4 (confirmatory test) NOT run. Finalists are not yet fixed; proposal awaiting the user's decision:
   G raw windows, D1 frozen `local`, Model C extended, ridge_physics.
* **R3b launched (2026-12-08, detached, `outputs/logs/prod_v1_matrix_r3b.log`)**: `matrix_production_v1_r3b.yaml`,
  9 runs, validation only: G raw windows with 100 epochs / patience 15 (3 seeds); D1 frozen pretrained `local` and
  `tokenizer` (3 seeds each). Purpose: seed spread for the pretrained-vs-raw gap and G's unconverged schedule.
  Resume after an interruption: rerun the same command with `--resume` (finished runs are skipped).
* **R3b finished (all 9 runs rc 0; REAL v1, validation only; `outputs/prod_v1/summary/results.csv`,
  `paired_vs_r3b_G_raw_e100_s1.csv`).** G raw windows, 100-epoch cap (all early-stopped, best epochs 50/72/64):
  0.000296 / 0.000290 / 0.000293 (mean 0.000293; the 40-epoch runs gave 0.000302). D1 frozen pretrained `local`
  seeds 0/1/2: 0.000320 / 0.000318 / 0.000308 (mean 0.000315); `tokenizer`: 0.000326 / 0.000325 / 0.000344 (mean
  0.000332). Seed 0 reproduces the earlier r3 runs exactly. Paired vs G e100 s1: `local` +0.000018 to +0.000030,
  `tokenizer` +0.000035 to +0.000054, every CI excludes 0 (the `local` s2 lower bound is ≈ 0). G seeds differ by
  ≤ 0.000006 (inconclusive). The conclusion stands with 3 seeds: the frozen pretrained encoder is ~7 % worse than
  backbone-free raw windows; note D1 kept the 40-epoch cap (best epochs 18–31, early-stopped or near it).

## Session 4 (night of 2026-12-08/09, DGX Spark): autonomous research on REAL Production DB v1

Mandate (user, 2026-12-08 evening): investigate *why* raw-window G beats Model C and every pretrained variant, treat
the pretrained transformer as a candidate not a requirement, look for better task-specific architectures, check
generalisation (crystal system, strain band, dataset size), keep v2 (≈4.46 M patterns) in mind, never touch test.
All numbers below: production data, **validation split only**, outputs under `outputs/prod_v1n/`.

### 4.0 Starting facts (from existing prediction files; `outputs/prod_v1/*/predictions_val.csv`)
* Data: ideal channel = stick pattern (4–60+ non-zero bins), perturbed = broadened (FWHM ≈ 0.25° 2θ), shifted and
  split reflections; label = RMS of the three signed axis strains; shear angles also vary (nuisance, not a target).
* Val MAE ×1e6 by crystal system (C ext s2 / D1 block9 pre / D1 local / full FT / G e100): cubic 568/322/258/256/220,
  hexagonal 454/429/230/250/205, trigonal 435/485/251/341/239, tetragonal 664/542/372/414/311, orthorhombic
  604/613/334/392/319, monoclinic 579/565/315/395/313, triclinic 617/555/345/371/348. G is best or tied in every
  system; low-symmetry systems are harder for every model.
* By strain band (same order): zero 474/721/279/365/275, very_low 390/336/153/163/148, low 414/440/194/258/170,
  low_mid 540/519/254/324/244, medium 650/623/403/468/377, high 687/570/418/479/404, very_high 805/593/458/458/427.
  Absolute error grows with strain (≈5–7 % relative above 0.5 %); exact-zero patterns are *not* predicted as zero
  (≈0.00028), and pretrained block9 is worst there (0.00072).
* Correction to an earlier description: G uses 290 window tokens (25-point windows, stride 12 points = 0.24°), not 139.

### 4.1 Hypotheses under test (night 1 matrix, `configs/experiments/matrix_night1.yaml`, 35 runs, seed 0)
* H-a (what G needs): ablate ideal channel, difference channel, max-normalisation, positional embedding, cross-window
  convolution, attention pooling, window size (0.25°/1°/2°), rendered (blurred) ideal.
* H-b (capacity/context): width 128/256, dilated convs (receptive field ≥ the ≈1° shifts at high angle), self-attention
  over window tokens; L1 / Huber loss (the metric is MAE and errors are heteroscedastic).
* H-c (physics-informed axis): on a uniform ln(sin θ) axis isotropic strain is a pure translation (Δ ln sin θ = −ε),
  so position-independent features should suffice (`model.axis=log_sin`, with and without positional embedding).
* H-d (new model H, `peak_token`): one token per ideal reflection; the perturbed pattern is resampled around each
  reflection in apparent-strain coordinates (2θ_k − 2 e tan θ_k), so a reflection with plane-spacing change ε appears at
  e = ε at any angle; tokens interact through a 2-layer transformer because the label is a dispersion over reflections.
  Sanity check on real rows: window maxima fall within the range of the true axis strains.
* H-e (pretraining objective): if strain *augmentation* during pretraining made deep features strain-invariant, the
  non-augmented `cag` checkpoints should keep more strain information at block9 than `aug` ones; `direct` vs `bispec`
  tests the target. Frozen D1 at `local` and `block9` for 4 further checkpoint variants.
* Data facts checked on the arrays (CPU, 2026-12-08): perturbed patterns are **noise-free** (smooth; second-difference
  roughness ≈ 0.04 of the signal std), all cell angles are unchanged (the `delta_*` columns are float noise, so no
  shear nuisance), zero-strain FWHM of the strongest reflection varies by structure (median 0.42°, 10–90 % 0.26–0.86°)
  and its maximum is offset from the ideal stick by −0.06 ± 0.09° (crude ±0.8° window; overlaps included). Consequence:
  the label is a deterministic function of the pair, so the remaining error is model/data-limited, not a noise floor.
* Added `data.cv={folds, fold, seed}`: structure-level K-fold inside train+val (test excluded, tested), to confirm
  rankings without re-using the single validation split for every decision.

### 4.2 Night-1 results (35 runs, all rc 0; seed 0; val MAE; `outputs/prod_v1n/n1_*`)
Reference `n1_G_base` = 0.000296, bit-identical to `r3b_G_raw_e100_s0` (refactor regression check passed).

| question | run → val MAE | reading (single seed unless replicated in 4.3) |
|---|---|---|
| Is the ideal reference needed? | perturbed only **0.002301** (train-mean level) | yes: without a reference absolute strain is not identifiable by G |
| Difference channel? | no diff 0.000286; diff only 0.000443 | the explicit difference is not needed; alone it is insufficient |
| Max-normalisation? | none 0.000268 | not needed (arrays are already on a 0–100 scale); slightly better without |
| Positional embedding? | none 0.000296 | **not needed**: G does not use absolute 2θ |
| Cross-window context? | no conv 0.000369; dilated ×4 0.000301; +2 attention layers 0.000280 | local context matters; a longer receptive field does not help |
| Pooling | mean 0.000289 | attention pooling not needed |
| Window size | 0.25° 0.000270; 0.5° 0.000296; 1° 0.000343; 2° 0.000395 | finer tokens are better (monotone) |
| Rendered ideal (σ 0.1°) | 0.000278 | small gain |
| Capacity | width 128 0.000277; 256 0.000261; 128+dil+attn 0.000266 | G is capacity-limited; gains are modest |
| Loss | L1 0.000277; Huber 0.000297 | L1 helps slightly |
| ln(sin θ) axis (H-c) | 0.000328; no pos 0.000320 | **not supported**: worse than the 2θ axis |
| **H peak tokens (H-d)** | base **0.000228**; no attention 0.000259; no ideal window 0.000270; K=32 0.000279; K=128 0.000271 (best epoch 15, unstable); lr 3e-4 0.000255 | **best model so far (−23 % vs G)**; inter-peak attention and the ideal context window both contribute |
| Pretraining objective (H-e) | `local`: 0.000323–0.000327 for all four variants (0.000315 for the default); `block9`: mpfull_aug_bispec 0.000518 (default), mpfull_aug_direct 0.000534, mpfull_cag_direct 0.000580, mp20_aug_bispec 0.000776, mpfull_cag_bispec 0.000907 | **H-e refuted**: strain-augmented checkpoints keep *more* strain information at depth than non-augmented ones; more pretraining data helps at depth; the `local` layer is insensitive to the pretraining recipe |

### 4.3 Night-2 (launched 2026-12-09 ~04:10 KST; `matrix_night2a.yaml`, `matrix_night2b.yaml`; 25 runs)
Seeds 1, 2 for H base / no-attention / no-ideal-window / K=128 and G width 256; H mechanism (fixed-2θ peak windows vs
strain coordinates, no angle scalars, finer/wider strain grid, deeper/wider); **measured-like reference**
(`data.reference=zero_strain`: the zero-strain perturbed pattern of the same structure replaces the ideal sticks; H
finds reflections by non-maximum suppression); data efficiency (10/25/50 % of train structures) for H and G.
New code: `data/corruptions.py` (reference-side and instrument-side corruptions, usable as `training.augment`),
`data.reference`, `data.cv`, H options `peak_source`, `coord`, `use_scalars`.

### 4.4 Robustness of trained models to reference and instrument errors (`scripts/robustness_eval.py`)
Validation split, clean-trained seed-0 models, one corruption at a time, labels unchanged. Val MAE ×1e6.
File: `outputs/prod_v1n/robustness_n1/robustness.csv`. (The `ref_swap` row of that file is invalid: it rolled the
batch by one row, which mostly kept the same structure; fixed to half a batch, to be re-run.)

| corruption | C ext. | G | G w256 | H | H no attn | H no ideal window |
|---|---|---|---|---|---|---|
| clean | 570 | 296 | 261 | 228 | 259 | 270 |
| reference lattice wrong by 0.05 % / 0.1 % / 0.2 % / 0.5 % / 1 % | 640 / 825 / 1297 / 3140 / 5521 | 404 / 614 / 1124 / 2830 / 5136 | 379 / 598 / 1120 / 2860 / 5257 | 365 / 592 / 1113 / 2821 / 5161 | 373 / 593 / 1106 / 2843 / 5280 | 381 / 598 / 1127 / 2873 / 5275 |
| 2θ zero offset 0.005° / 0.01° / 0.02° / 0.05° | 573 / 583 / 620 / 883 | 299 / 311 / 355 / 592 | 265 / 278 / 324 / 551 | 235 / 256 / 317 / 596 | 261 / 276 / 328 / 604 | 274 / 290 / 342 / 608 |
| reference reflections missing 10 % / 30 % / 50 % | 771 / 1402 / 2161 | 649 / 1623 / 2534 | 924 / 2144 / 2990 | 324 / 684 / 1233 | 392 / 860 / 1435 | **281 / 324 / 434** |
| reference intensities ×lognormal σ 0.3 / 1.0 | 695 / 4278 | 334 / 1539 | 308 / 1427 | 258 / 1016 | 306 / 1178 | **298 / 468** |
| reference position jitter σ 0.02° / 0.05° / 0.1° | 596 / 830 / 1717 | 320 / 559 / 1419 | 289 / 538 / 1392 | 264 / 599 / 1633 | 294 / 604 / 1517 | 287 / 565 / 1562 |
| spurious reference reflections 2 / 5 | 1419 / 2476 | 526 / 982 | 399 / 690 | 573 / 1078 | 746 / 1475 | 522 / 1004 |
| Gaussian noise 0.5 % / 1 % / 2 % of max | 593 / 691 / 943 | 296 / 313 / 440 | 262 / 272 / 406 | 229 / 244 / 347 | 265 / 303 / 481 | 271 / 278 / 322 |
| shot noise, 1000 counts at max | 575 | 297 | 262 | 229 | 260 | 271 |
| smooth background 2 % / 10 % | 978 / 2579 | 441 / 1558 | 423 / 1799 | 416 / 1409 | 674 / 1743 | **315 / 462** |
| extra Gaussian broadening σ 0.05° / 0.1° | 698 / 1476 | 390 / 944 | 367 / 901 | 359 / 935 | 404 / 1036 | 330 / 711 |
| impurity peaks 2 % / 10 % | 575 / 632 | 303 / 584 | 285 / 894 | 229 / 265 | 259 / 305 | 271 / 273 |

Findings (experimentally supported, clean-trained models):
1. **Reference lattice scale is the dominant real-world limit and is model-independent.** A reference whose lattice
   parameter is off by 0.1 % costs ≈ 0.0006 MAE for every model (2–3× the clean error); at 0.5 % every model is worse
   than predicting the train mean (0.0025). This is physics, not architecture: an isotropically mis-scaled reference is
   indistinguishable from an isotropic strain. Typical DFT (PBE) cells are off by ~1 %, so **absolute axis-RMS strain
   from a database reference is not measurable at the 0.1 % level by any of these models**; a measured unstrained
   reference (or a reference-scale-invariant target, see 4.5) is required.
2. **2θ zero offset is the dominant instrument limit**: 0.02° costs 20–40 %, 0.05° doubles the error of the best
   models and erases H's advantage. Unlike (1) it is identifiable in principle (constant Δ2θ vs ∝ tan θ).
3. Counting/Gaussian noise up to 1 % of the maximum is harmless for G/H; shot noise is negligible.
4. H is far more tolerant than G or C of missing reference reflections and impurity peaks. **H without the ideal
   context window uses the reference only for reflection positions and is the most robust model** to missing or
   mis-weighted reference reflections and to background (e.g. 50 % of reflections missing: 434 vs 1233 for H and
   2161 for C), at a clean cost of 0.000270 vs 0.000228.
5. Wider G (w256) is *less* robust than G to missing reflections and impurities: clean validation MAE alone would
   have selected a more fragile model.
6. Equal-information note: Model C, G and H all receive the same two inputs (ideal + perturbed); Model A and
   "G perturbed-only" receive only the measured pattern and both sit at train-mean level.

### 4.5 Night-2 results (25 runs, all rc 0; REAL v1, validation only; `outputs/prod_v1n/n2_*`; written 2026-12-09)

Seed replication (val MAE ×1e-6, seeds 0/1/2; seed 0 = the night-1 run):

| model | params | seeds | mean | 3-seed ensemble |
|---|---|---|---|---|
| H base (K=64, 2 attn layers) | 417 k | 228 / 237 / 250 | 238 | 219 |
| H K=128 | 417 k | 271 / 234 / 239 | 248 | 220 |
| H no inter-peak attention | – | 259 / 266 / 265 | 263 | 249 |
| H no ideal context window | – | 270 / 274 / 309 | 284 | 257 |
| G width 256 | – | 261 / 258 / 247 | 255 | 239 |
| G base (R3b, e100) | 81 k | 296 / 290 / 293 | 293 | – |

Paired differences of seed-averaged absolute error, structure-level bootstrap (100 val structures, 4000 resamples):
H − G w256 = −16.6 [−27.7, −6.1]; H − H no-attn = −24.8 [−32.5, −17.2]; H − H no-ideal = −46.1 [−56.5, −35.4];
H − H K128 = −9.7 [−15.4, −3.7]; H no-attn − G w256 = +8.2 [−3.1, +20.1] (not separated).

Single-seed mechanism ablations of H (seed 0; H base seed 0 = 228, seed range 228–250):
two-theta windows instead of strain coordinates 245; no scalars (intensity, tan θ, angle features) 284;
M = 257 strain points 255; e_max 0.03 245; 4 attn layers 255; width 256 + 4 layers 234.
Measured-like reference (zero-strain pattern of the same structure instead of ideal sticks):
G 280 (ideal: 293 mean), G w256 258 (255), H with NMS peak finding 245 (238).
Data efficiency (fraction of the 800 train structures; seed 0): H 359 / 309 / 310 / 228 at 10 / 25 / 50 / 100 %;
G base 961 / 525 / 359 / 296.

Breakdown of seed-mean abs. error (×1e-6) by strain band: very_high (true ≈ 0.0084) H 307, H no-attn 361, G w256 403;
zero strain H 128, H no-attn 218, G w256 132; other bands within ±15 of each other. By crystal system H is best or
tied everywhere; all models are ≈ 1.5× worse on orthorhombic/tetragonal/monoclinic/triclinic (257–282) than on
cubic/hexagonal/trigonal (170–190).

Conclusions:
* **Supported**: H beats the best G on the same validation split across 3 seeds, but the margin over a *wide* G is
  small (≈ 7 %, CI excludes 0) — most of H-vs-G-base in night 1 was capacity. Inter-peak attention is worth ≈ 10 %
  (CI excludes 0); without it H is not separable from wide G.
* **Supported**: the seed spread (±10–20) is as large as most night-1 single-seed differences. Night-1 single-seed
  rankings inside ±20 (K=128 "worse", lr, most G ablations) are not established. K=128 seed 0 was an outlier.
* **Supported**: H's gain over G is concentrated at the largest strains (very_high band), and the gain from attention
  at the largest strains and at exactly zero strain. *Hypothesis* (untested): fixed two-theta windows lose large
  shifts/overlaps that reflection-centred sampling keeps; attention lets a peak's shift be checked against others.
* **Not supported**: that apparent-strain coordinates are what makes H work (two-theta windows around each reflection:
  245, inside the seed range). Reflection-centred tokens + per-reflection scalars matter (no scalars: 284, single seed).
* **Supported**: an ideal stick pattern is not needed: a measured zero-strain pattern of the same structure is as good
  a reference for G and H. What the models need is *some* unstrained reference with the correct lattice.
* **Supported**: H is much more data-efficient than G base (10 % of structures: 359 vs 961). More capacity/depth in H
  does not help at 800 structures (L4 255, w256+L4 234); to be revisited on v2.
* 3-seed ensembles gain ≈ 8 % for every family (H 219).

### 4.6 Isotropic vs anisotropic strain under reference/instrument error (`outputs/prod_v1n/robustness_n2/`; written 2026-12-09)

Multi-target runs (`matrix_night3.yaml` group mt; seed 0; clean val MAE ×1e-6, rms / mean / dev, where
strain_rms² = strain_mean² + strain_dev², mean = signed mean of the three axis strains, dev = their population std):
H 223 / 166 / 274; G base 286 / 212 / 343. The auxiliary targets do not hurt strain_rms (H 223 vs 228–250 single-target).

Validation MAE ×1e-6 of the clean-trained multi-target H under input corruption (`robustness_n2/robustness.csv`):

| corruption | strain_rms | strain_mean | strain_dev |
|---|---|---|---|
| clean | 223 | 166 | 274 |
| reference lattice mis-scale 0.05 / 0.1 / 0.2 / 0.5 / 1 % | 351 / 568 / 1101 / 2820 / 5287 | 529 / 1001 / 1970 / 4677 / 7899 | 283 / 299 / 354 / 640 / 1415 |
| 2θ zero offset 0.01 / 0.02 / 0.05° | 250 / 310 / 595 | 259 / 431 / 1040 | 277 / 280 / 309 |

(G multi-target shows the same pattern: strain_dev 343 → 376 at 0.1 %, 439 at 0.2 %, 386 at 0.05° offset.)

* **Supported**: the whole sensitivity of strain_rms to reference lattice scale and to zero offset sits in the
  isotropic component. The anisotropic component (strain_dev) is almost unaffected up to 0.2 % mis-scale and 0.05°
  offset *without any robustness training*. Real-world reading: with a database (DFT) reference, **anisotropic strain
  is measurable, isotropic strain and therefore strain_rms are not**; strain_rms needs a measured unstrained reference.
* Training H with reference mis-scale augmentation of ±1 % (`n3_H_mt_aug_refscale`) makes strain_dev flat in the
  mis-scale (565 / 558 / 545 / 504 / 699 at 0.05–1 %) but doubles its clean error (574 vs 274); strain_mean falls to
  train-mean level, as it must. *Hypothesis under test (night 4)*: the clean cost comes from H's ±2 % apparent-strain
  window being too narrow for strain + 1 % mis-scale, not from a real information loss.
* Measured-reference models (`n2_*_refzero`) are as accurate clean but fragile when only the measured pattern is noisy
  (G: 860 at 1 % noise vs 316 with ideal sticks; H: 313 vs ≈ 250) and to background. The reference-side corruptions
  (drop/jitter/extra) were designed for stick references and are not meaningful for these two columns.
* `ref_swap` (reference of a different structure, bug fixed) gives 4500–6700 for every model: no model ignores the
  reference.

### 4.7 Structure-level 5-fold cross-validation (`matrix_cv1.yaml`, `outputs/prod_v1cv/`, 20 runs, seed 0; written 2026-12-09)

Folds partition the 900 train+val structures (test structures excluded by construction); every structure is predicted
once by a model that did not train on it. MAE ×1e-6 per fold and pooled over 27 000 samples:

| model | folds 0–4 | pooled |
|---|---|---|
| H base | 269 / 255 / 245 / 247 / 244 | 251.8 |
| H no attention | 269 / 269 / 253 / 266 / 264 | 264.3 |
| G width 256 | 264 / 260 / 252 / 259 / 264 | 259.7 |
| G base | 302 / 300 / 292 / 306 / 305 | 301.0 |

Paired differences (structure bootstrap over 900 structures): H − G w256 = −7.8 [−12.5, −2.9];
H − H no-attn = −12.4 [−16.0, −8.9]; H no-attn − G w256 = +4.6 [−0.2, +9.4]; G w256 − G base = −41.3 [−45.5, −37.2];
H − G base = −49.2 [−54.3, −44.1].

* **Supported (and a correction of 4.5)**: on 9× more held-out structures H's margin over a wide G is ≈ 3 %, not 7 %,
  and attention is worth ≈ 5 %, not 10 %. Both remain statistically separated, but the practically large step is
  G base → wide G (−14 %), i.e. capacity of the per-window encoder, not the peak-token representation. The single
  validation split, reused for ~100 runs, was mildly optimistic for H.
* **Replicated**: attention matters at exactly zero strain (H 129, H no-attn 219, G w256 140) and H is ahead of G at
  the largest strains (335 vs 371); elsewhere all three are within ≈ 10.
* H's real advantages are data efficiency (4.5) and tolerance of an incomplete reference (4.4), not clean accuracy.
* Data efficiency including Model C extended (same structure subsets, seed 0, val MAE ×1e-6 at 10 / 25 / 50 / 100 % of
  the 800 train structures; `outputs/prod_v1/collab/C_ext40_frac*_s0`): Model C ext 2127 / 1063 / 911 / 647;
  G base 961 / 525 / 359 / 296; H 359 / 309 / 310 / 228. H with 80 structures beats Model C with 800.

### 4.8 Robustness by training-time augmentation (`matrix_night3.yaml` groups aug/aug2, seed 0; `outputs/prod_v1n/robustness_n3/`)

Val MAE ×1e-6 (strain_rms; validation split; severities inside the trained range unless marked *):

| condition | H clean-trained | H aug-all | H multi-target aug-all | G aug-all | H no-ideal aug-all |
|---|---|---|---|---|---|
| clean | 228 | 301 | 279 | 330 | 342 |
| 30 % / 50 %* reference reflections missing | 684 / 1233 | 347 / 433 | 350 / 451 | 428 / 569 | 378 / 450 |
| 5 extra reference reflections* | 1078 | 309 | 303 | 345 | 370 |
| background 10 %* | 1409 | 316 | 302 | 359 | 386 |
| noise 2 %* | 347 | 309 | 293 | 335 | 353 |
| zero offset 0.02° / 0.05° | 317 / 596 | 312 / 366 | 284 / 319 | 336 / 397 | 349 / 424 |
| broadening σ 0.05° / 0.1°* | 359 / 935 | 302 / 582 | 306 / 640 | 350 / 675 | 359 / 572 |
| reference mis-scale 0.1 % / 0.5 % | 592 / 2821 | 551 / 2671 | 536 / 2788 | 589 / 2709 | 562 / 2721 |

Single-factor runs: instrument-only augmentation clean 269 (background 10 %: 290); zero-offset-only clean 288
(0.05°: 365); reference-only clean 325 (best epoch 9, unstable).

* **Supported**: every measurement- and reference-side defect except lattice mis-scale is learnable by augmentation.
  One model (H multi-target, all augmentations) stays within 279–320 over missing/extra reflections, intensity
  errors, 2 % noise, 10 % background, 0.05° zero offset and impurities, where the clean-trained H ranges 228–1409.
  The price is ≈ 20–30 % clean error (228 → 279/301) in a single seed.
* **Supported**: zero offset is identifiable (0.05°: 596 → 319–366 after augmentation), as predicted from its
  different angle dependence; lattice mis-scale is not (unchanged by augmentation) and only the anisotropic
  component escapes it (4.6: strain_dev 335 / 675 at 0.1 / 0.5 % for the augmented multi-target H).
* With augmentation the "no ideal window" variant loses its robustness advantage (342 clean, no better anywhere):
  the full H learns to distrust the reference window. Auxiliary targets help under augmentation (279 vs 301, 1 seed).
* Ranking by clean validation MAE and ranking by robustness disagree; a deployable model should be selected on a
  corrupted-validation suite, not on clean MAE.

### 4.9 Regression status (2026-12-09)

`ruff check src scripts tests`: clean. `pytest -m "not slow"`: 108 passed, 2 skipped, **1 failed**:
`tests/test_pretrained.py::test_cuda_bf16_close` (pooled backbone feature, bf16 autocast vs fp32, tolerance 5 %).
Not caused by this session's changes (backbone code untouched) and it does not affect any result here (all runs are
fp32). The test draws *unseeded uniform noise* as input; measured relative deviation on the DGX: 4.9–15.7 % over four
seeds of noise, 3.2 % on 64 real v1 perturbed patterns. Left failing on purpose rather than loosening the tolerance:
bf16 pooled features of the pretrained backbone differ from fp32 by a few per cent, which matters if bf16 is
considered for v2 throughput. Decision for the user: seed the test / test on realistic input, or keep bf16 off.

### 4.10 Reference-scale-invariant anisotropic strain (`matrix_night4.yaml`, `matrix_night5.yaml`, seed 0; `outputs/prod_v1n/robustness_n{4a,5}/`)

strain_dev val MAE ×1e-6 under reference lattice mis-scale (validation split):

| model (H unless noted) | clean | 0.05 % | 0.1 % | 0.2 % | 0.5 % | 1 % |
|---|---|---|---|---|---|---|
| 3 targets, clean-trained (4.6) | 274 | 283 | 299 | 354 | 640 | 1415 |
| 3 targets, mis-scale aug ±1 % | 574 | 565 | 558 | 545 | 504 | 699 |
| 3 targets, aug ±1 %, window ±4 % / 257 pts | 582 | 581 | 578 | 580 | 517 | 568 |
| 3 targets, aug ±0.2 % | 302 | 304 | 306 | 310 | 515 | 1208 |
| G w256, 3 targets, aug ±1 % | 503 | 505 | 506 | 506 | 511 | 636 |
| **strain_dev only, clean-trained** | 280 | 286 | 301 | 342 | 641 | 1359 |
| **strain_dev only, aug ±1 %** | **310** | **310** | **312** | **314** | **315** | **349** |

* **Refuted**: the clean cost of mis-scale augmentation is not H's ±2 % sampling window (±4 % window: unchanged).
* **Supported**: the cost came from the multi-target loss. Under mis-scale augmentation strain_mean and strain_rms are
  unidentifiable, their irreducible losses dominate, and strain_dev is learned badly (also for G). With strain_dev as
  the only target, ±1 % augmentation costs 11 % clean (280 → 310) and makes the prediction flat up to 0.5 %
  (315) and nearly flat at 1 % (349), i.e. across the whole range of DFT-cell errors. It is also insensitive to a
  0.05° zero offset (318).
* **Main practical conclusion of session 4**: on Production DB v1, the anisotropic part of the axis strain can be
  predicted to ≈ 0.0003 from the measured pattern plus a *database-quality* reference, whereas strain_rms (and any
  isotropic quantity) requires a reference lattice accurate to better than ≈ 0.05 %. Single seed; to be replicated
  and cross-validated; real data additionally differ by thermal expansion (isotropic for cubic only), which v1 does
  not model.

### 4.11 Replication of the reference-scale-invariant strain_dev model (`matrix_night6{a,b}.yaml`; `outputs/prod_v1n/robustness_n6/`)

strain_dev-only models, val MAE ×1e-6, seeds 0 / 1 / 2:

| H, strain_dev only | clean | mis-scale 0.2 % | 0.5 % | 1 % | zero offset 0.05° |
|---|---|---|---|---|---|
| clean-trained | 280 / 277 / 297 | 342 / 337 / 378 | 641 / 658 / 694 | 1359 / 1444 / 1501 | 310 / 302 / 324 |
| mis-scale aug ±1 % | 310 / 291 / 298 | 314 / 299 / 290 | 315 / 314 / 313 | 349 / 359 / 376 | 318 / 315 / 327 |

Other single-seed runs with ±1 % mis-scale augmentation: G w256 293 clean / 312 at 0.5 % / 373 at 1 %; H without
attention 320 / 334 / 389; H with all augmentations (4.8 set + mis-scale) 415 clean / 481 / 647.

* **Supported (3 seeds)**: invariance to reference lattice scale costs ≈ 5 % clean (mean 285 → 300) and holds to
  0.5 % (314) with a mild rise at 1 % (361). The result is not specific to H: a wide G reaches the same numbers.
* **New caution**: single-factor augmentation makes models *more* fragile to the factors that were not augmented.
  The mis-scale-augmented H is worse than the clean-trained H under 10 % background (3475–3905 vs 1691–2045),
  missing reflections (50 %: ≈ 2000 vs ≈ 1400) and extra reference reflections; the mis-scale-augmented wide G is
  far worse still (background 2 %: 3367; 1 % noise: 845; 10 % missing reflections: 2516).
* Training on all corruptions at once gives a uniformly robust strain_dev model (413–499 over every in-range
  condition, 481 at 0.5 % mis-scale) but at a 45 % clean cost (285 → 415, single seed). *Hypothesis*: 800 structures
  are too few to learn all invariances at once; v2 (≈ 150× more patterns) is the natural test.

### 4.12 Why all-corruption training cost 45 % clean error (`matrix_night7.yaml`, seed 0; `outputs/prod_v1n/robustness_n7/`)

H, strain_dev only, val MAE ×1e-6 (single seed; `n5_H_dev` is the clean-trained reference, 100 epochs / patience 15):

| run | epochs (best) | clean | mis-scale 0.5 % | 1 % | 30 % missing refl. | 5 extra refl. | background 10 % | noise 2 % |
|---|---|---|---|---|---|---|---|---|
| clean-trained (`n5_H_dev`) | 100 (89) | 280 | 641 | 1359 | 748 | 1079 | 1691 | 446 |
| all-aug, 100 ep / pat 15 (`n6_H_dev_augfull`) | 49 (34) | 415 | 481 | 647 | 499 | 421 | 455 | 421 |
| all-aug, 250 ep / pat 40 (`n7_H_dev_augfull_long`) | 245 (205) | 316 | 351 | 385 | 392 | 337 | 335 | 339 |
| all-aug, long, width 256 + 4 layers (2.58 M params) | 250 (212) | 302 | 314 | 351 | 381 | 324 | 332 | 327 |
| all-aug, long, 50 % of train structures | 234 (194) | 348 | 345 | 385 | 414 | 356 | 396 | 358 |
| clean-trained, 50 % of train structures (100 ep) | 75 (60) | 317 | 737 | 1458 | 713 | 1294 | 1520 | 441 |

* **Most of the 45 % clean cost in 4.11 was under-training, not a data limit.** The short run early-stopped at
  epoch 34 on a noisy validation curve; with 250 epochs / patience 40 the same model reaches 316 clean (13 % above
  the clean-trained 280) and is better than the short run under every condition. The 4.11 hypothesis "800
  structures are too few to learn all invariances at once" is **not supported** in that form.
* Capacity helps a little more (302 clean, 8 % above clean-trained; 6× the parameters). Halving the training
  structures costs 10 % with all augmentations (316 → 348) and 13 % without (280 → 317): augmentation does not make
  the model more data-hungry.
* The long all-aug H is within 316–392 for every in-range condition and beats the clean-trained model wherever
  the defect is non-trivial. Not fixed by augmentation: reference jitter ≥ 0.05° (621), broadening 0.1 (996),
  both outside the training ranges (0.03°, 0.05), and a swapped reference (4581, as it should be).
* Confound (the clean-trained reference used 100 epochs, best epoch 89) is resolved in 4.13.

### 4.13 Matched-schedule cost of all-corruption training (`matrix_night8{a,b,c}.yaml`; `outputs/prod_v1n/robustness_n8/`)

H, strain_dev only, all runs 250 epochs / patience 40, val MAE ×1e-6, seeds 0 / 1 / 2:

| condition | clean-trained | all-aug | clean-trained wide (w256, L4; seed 0) | all-aug wide (seed 0) |
|---|---|---|---|---|
| clean | 275 / 261 / 268 | 316 / 318 / 334 | 250 | 302 |
| mis-scale 0.2 % | 354 / 328 / 336 | 328 / 330 / 349 | 326 | 305 |
| mis-scale 0.5 % | 653 / 645 / 677 | 351 / 343 / 375 | 626 | 314 |
| mis-scale 1 % | 1389 / 1413 / 1570 | 385 / 438 / 464 | 1437 | 351 |
| 30 % missing reflections | 813 / 871 / 818 | 392 / 405 / 431 | 862 | 381 |
| 5 extra reflections | 1157 / 1148 / 877 | 337 / 341 / 358 | 1232 | 324 |
| background 10 % | 1527 / 1690 / 2044 | 335 / 377 / 377 | 1989 | 332 |
| noise 2 % | 452 / 477 / 502 | 339 / 334 / 356 | 474 | 327 |
| zero offset 0.05° | 312 / 307 / 332 | 319 / 322 / 337 | 299 | 297 |
| reference jitter 0.05° (out of range) | 699 / 695 / 706 | 621 / 620 / 629 | 688 | 589 |
| broadening 0.1 (out of range) | 1071 / 985 / 1006 | 996 / 1070 / 1062 | 984 | 957 |

* **Supported (3 seeds)**: with matched schedules the clean cost of all-corruption training is ≈ 20 % (mean 268 →
  323); the wide model shows the same ratio (250 → 302, single seed). The 8–13 % in 4.12 understated it because the
  clean reference was under-trained too: the long schedule improves clean-trained strain_dev from 280 / 277 / 297
  (4.11) to 275 / 261 / 268.
* The all-aug model is better than the clean-trained one from ≈ 0.2 % mis-scale, 10 % missing reflections, 2 extra
  reflections, 2 % background or 2 % noise upward, and never worse by more than the clean gap. Results replicate
  across seeds (all-aug spread 316–334 clean).
* Clean-trained models do not become more robust with capacity or schedule (wide: 1437 at 1 % mis-scale).
* Outside the augmentation ranges (jitter 0.05°, broadening 0.1) augmentation gives little or nothing.
* Schedule note: every earlier 100-epoch / patience-15 result is likely a few percent under-trained; rankings in
  4.5–4.7 used one schedule for all models, so comparisons stand, absolute numbers are conservative.

## Session 5 (2026-12-09): redirect to reference-guided multi-parameter inference for Production DB v2

**Direction (user, 2026-12-09).** Stop optimising clean scalar `strain_rms` on v1. Long-term goal: general-purpose,
reference-guided inference of several physical parameters. Priorities: (1) independent heads vs fundamental strains
with derived quantities; (2) symmetry, axis-label ambiguity, identifiability, lattice ratios vs deformation gradient
vs strain tensor; (3) audit H for v2; (4) flexible multi-target heads, normalisation, masks, per-target evaluation;
(5) multi-scale windows / H+G hybrid only if experiments justify them; (6) v2-compatible development benchmark only
if the exact generator or representative data is accessible; (7) interpretable physics baselines, accuracy /
robustness / throughput / memory; (8) primary material targets vs nuisance parameters.

**Production DB v2 generation parameters as relayed from the generator's author (not verified against code or data):**
axial stretch along a, b, c from a truncated Gaussian (σ = 0.03, bounds ±0.05); six signed shear terms (magnitude not
given); crystallite size 8–50 nm; thermal vibration; preferred orientation; background variation and instrumental
noise; 2θ zero shift; detector distance, slit half-height, sample half-height; **no** independent microstrain
broadening. Intended AI targets include six dimensionless deformed/initial lattice-length and lattice-angle ratios.

**v2 generator / data access.** Neither the v2 generator code nor any v2 pattern is on this machine or in the
repository (`origin/main` holds only the Model C training code and v1 metadata; `pysimxrd` is not installed and both
session-2 surrogates failed the v1 fidelity checks, R1). No v2-compatible benchmark is built; everything below about
v2 is geometry or a v1 analogue and is labelled so. **Needed from the generator's author**: the generator script and
config (or ≈ 1000 representative v2 samples with all labels), the shear parametrisation and range, the cell setting
used for the lattices, and the definition of the six ratio targets (in particular the angle ratios).

### 5.1 New derived targets and matrices
* `strain_min/mid/max` (sorted axis strains; independent of axis labelling) and `hydrostatic_strain` (derived as
  ∛Π(1+ε_i) − 1 when the cell angles are unchanged; equals the lattice-determinant value to 1e-15 on v1) are
  derived on load (`data/paired.py`, `data/schema.py`).
* `matrix_night9{a,b}.yaml`: H with targets {a,b,c}, {min,mid,max}, hydrostatic, all seven, and long-schedule
  single-target rms / mean baselines. `matrix_night10.yaml`: sorted targets with window half-width 0.4 / 1 / 5 %
  (v1 analogue of v2's strain-to-window ratio). Running.

### 5.2 Geometric audit (`scripts/v2_identifiability_audit.py`, `outputs/v2_audit/`; geometry on v1 reference structures, NOT v2 data)
746 of the 900 train+validation structures could be put in the dataset's cell setting (spglib refined cell, metric
equal to `lattice_before` within 1e-3) and are used; the other 154 are skipped, not guessed.

*Identifiability.* A powder pattern depends on the deformed cell only through its metric tensor G (6 numbers: three
lengths, three angles). The rotation part of a deformation gradient F (9 numbers) is unobservable; the six
length/angle ratios, G, the right stretch U and the Green–Lagrange tensor E = ½(FᵀF − I) in the lattice frame are
equivalent parametrisations of what is observable. In addition, deformed cells related by a rotation of the
reference crystal's Laue group give the same pattern, so labels in a fixed axis order are identifiable only up to
that orbit. Mean number of distinct six-ratio label vectors per pattern for a generic deformation: cubic 22.1,
hexagonal 11.1, tetragonal 7.3, trigonal 5.3, orthorhombic 4, monoclinic 2, triclinic 1.
  * Lengths: ambiguous for cubic (a, b, c exchange), hexagonal / trigonal / tetragonal (a, b exchange or mix); c is
    identifiable for the uniaxial systems; all three for orthorhombic, monoclinic, triclinic.
  * Angles: the *sign* of an angle change away from a symmetry-fixed value is not identifiable. Orthorhombic: any two
    of the three angle changes can flip sign together (4 images); monoclinic: α and γ changes flip together.
  * Consequence for v2 targets: train and evaluate with a symmetry-aware (orbit-minimum) loss/metric, or predict
    symmetry invariants; a plain per-component loss on six ratios has an irreducible error for 5 of the 7 systems.
  * v1 (axial only): the validation-set floor for labelled per-axis strain MAE from this ambiguity alone is ≈ 0.00060
    overall (cubic 0.0028, tetragonal 0.0017, trigonal 0.0014, hexagonal 0.0010, others 0).

*H's ±2 % window under v2's axial distribution (shear assumed 1° s.d. where stated; ASSUMPTION).*
  * 31 % of the tracked reflections move outside the ±2 % window (35 % with the assumed shear); median |shift|
    1.35 %, 95th percentile 3.6 % (v1: 0.18 %, 0.84 %, none outside).
  * Symmetry-equivalent reflections split: within-peak spread median 0.5 %, 95th percentile 1.9 % in strain units
    (cubic median 2.4 %); with the assumed shear 1.4 % / 3.6 %.
  * The reflection nearest to a reference position belongs to a different reference peak in 64 % of cases (v1: 30 %,
    dominated by dense low-symmetry patterns): local "which peak is which" association becomes unreliable.
  * Scherrer widths for 8–50 nm (K = 0.9): FWHM 1.0–1.3° at 8 nm, 0.16–0.21° at 50 nm; in H's strain coordinate a
    single 8 nm peak is 5 % wide at 2θ = 20° and 2.5 % at 40°, i.e. wider than the whole ±2 % window.
  * Conclusion: H as built cannot cover v2. The window must reach at least ±5–6 %, and at that width windows of
    neighbouring peaks overlap heavily, so the per-peak picture needs indexed (hkl-aware) tokens or a global view.

### 5.3 H cannot attribute strain to axes (`n9_H_axes`, real v1 validation, seed 0)
Targets strain_a/b/c jointly: val MAE 0.00272 / 0.00280 / 0.00262, no better than predicting the sample's mean
strain for all three axes (0.00275), in **every** crystal system including orthorhombic (0.00300), monoclinic and
triclinic where no symmetry ambiguity exists. The model does learn the isotropic part (|mean| error 0.00035) and
overfits the rest (training loss falls, validation does not). Interpretation: H's tokens carry peak position and
intensity but not which lattice direction a reflection probes; assigning shifts to axes requires indexing the
pattern, which does not generalise from 800 structures. Scalar invariants (rms, mean, dev) hid this.

### 5.4 v1 instrument function (real v1, unstrained **training** patterns, 211 isolated peaks of 44 structures)
Perturbed peaks are asymmetric and displaced to low angle relative to the reference sticks: centroid −0.22° at
10–20°, −0.14° at 30–40°, −0.04° at 50–60°, ≈ 0 at 70–80°; FWHM 0.64° → 0.11° over the same range (an
axial-divergence-like profile). Read with a symmetric profile this is an apparent tensile strain of 0.1–0.3 % that
depends on the structure's peak angles. v2 varies exactly these instrument parameters (detector distance, slit and
sample half-heights) per sample, so they are nuisance variables that bias strain if ignored.

### 5.5 Physics baseline: indexed whole-pattern lattice refinement (`scripts/physics_lattice_refine.py`)
No learning: reference reflections (hkl, intensity from pymatgen) are moved to the positions a trial (ε_a, ε_b, ε_c)
predicts, convolved with an instrument profile calibrated per 5° band on unstrained training patterns, and matched
to the perturbed pattern by cosine similarity (coarse-to-fine grid search). Smoke test on 6 validation structures
(180 samples): symmetry-aware per-axis MAE 0.00023, rms 0.00015, mean 0.00010, dev 0.00016. Full validation run in
progress (`outputs/prod_v1/physics_refine/`); results to be added in 5.6.

### 5.6 Physics baseline, full validation (`outputs/prod_v1/physics_refine/`; real v1, 80 of 100 val structures, 2400 samples)
Val MAE ×1e-6; H numbers are the existing runs restricted to the same 2400 samples (single seed).

| quantity | physics refinement | H |
|---|---|---|
| strain_rms | 155 (median 98) | 238 (`n1_H_base`) |
| strain_dev | 164 | 285 (`n8_H_dev_long_s0`); 272 derived from `n9_H_sorted` |
| strain_mean | 99 | 166 (derived from `n9_H_sorted`) |
| sorted axis strains | 228 | 429 (`n9_H_sorted`) |
| per-axis, nearest symmetry-equivalent label | 312 (median 184) | not available (plain H: 2700, 5.3) |
| per-axis, as labelled | 873 | 2700 |

* Per system (symmetry-aware per-axis): monoclinic 209, orthorhombic 227, triclinic 331, cubic 358, tetragonal 398,
  trigonal 435, hexagonal 457. 2.1 % of samples are off by > 0.001 (wrong local maximum / wrong axis assignment in
  pseudo-symmetric cells: triclinic sorted error is 198 but per-axis 331).
* Weak point: zero-strain samples (rms 400, dev 367): the estimate is unbiased per axis, so noise in three axes
  always adds a positive rms; the learned models are better there (H ≈ 130–220, 4.7).
* Cost: 1.8 s per sample on the shared GPU (15 625-point coarse grid + 4 refinements, 4 restarts), three orders of
  magnitude slower than H; the search grows as (range/resolution)^n, so six parameters over v2's ±5 % are not
  feasible by grid search. It also needs the instrument profile, which v2 varies per sample.
* Reading: with indexed reflections and a calibrated profile, v1 holds far more information than H extracts
  (35–45 % lower error on every scalar, and the axes resolved). The missing ingredient in H is the index, not capacity.

### 5.7 Independent heads vs fundamental strains with derived quantities (`matrix_night9{a,b}.yaml`; real v1 validation, 3000 samples, seed 0, 250 epochs / patience 40)
Val MAE ×1e-6:

| how the quantity is obtained | rms | mean | dev | hydrostatic | sorted axes |
|---|---|---|---|---|---|
| single-target model per quantity | 229 | 136 | 275 (`n8_H_dev_long_s0`) | 137 | – |
| one model, 3 sorted strains, others derived analytically | 230 | 161 | 262 | 161 | 413 |
| one model, 7 independent heads (direct) | 211 | 141 | 252 | 141 | 391 |
| same 7-head model, derived from its sorted heads | 213 | 141 | 253 | 140 | 391 |

* Deriving redundant quantities from fundamental strains costs nothing measurable: within the 7-head model, direct
  and derived values agree to 1–2 ×1e-6 on every quantity. The direct heads are not exactly self-consistent
  (|rms − √(mean² + dev²)| averages 41 ×1e-6), the derived ones are by construction.
* What helps is *training* on several related targets: the 7-head model beats the single-target models on rms
  (211 vs 229) and dev (252 vs 275) and the 3-target model on everything; mean / hydrostatic are unchanged within
  seed noise (136–141). Single seed: the rms / dev gains (≈ 8 %) are comparable to the seed spread measured earlier
  (±10–20) and need replication before being claimed.
* Recommended design: predict a minimal set of fundamental, symmetry-safe strain quantities, derive the rest
  analytically for reporting, and use redundant quantities only as auxiliary training losses if replication
  confirms the gain.
* `hydrostatic_strain` and `strain_mean` differ by 8 ×1e-6 on average in v1 (second order in strain), so they are
  one target in practice; in v2 (±5 %) the difference will be ≈ 25× larger and they should not be merged.
* Per-axis targets fail in H (5.3); sorted axes work (413) but are far from the physics baseline (228, 5.6).

### 5.8 Window half-width vs strain range (`matrix_night10.yaml`; v1 analogue, NOT v2; sorted-axis targets, seed 0)
Mean val MAE over the three sorted strains ×1e-6, 129 samples per window in every case:

| window half-width | 0.4 % (strain/window = 2.5, v2's ratio) | 1 % | 2 % (`n9_H_sorted`) | 5 % |
|---|---|---|---|---|
| sorted-axis MAE | 558 | 398 | 413 | 406 |

* A window 2.5× narrower than the strain range (H's situation on v2) costs 35 %, a degradation rather than a
  collapse on v1; on v2 it would add to peak crossing, splitting and size broadening (5.2), which v1 cannot test.
* Widening the window to 5 % at the same number of samples (2.5× coarser sampling) costs nothing on v1. For v2 the
  window can therefore be widened to ±5–6 % without more samples per token; whether that resolution suffices for
  v2's narrowest peaks (50 nm: FWHM ≈ 0.4 % in strain units at 40°) is untested.
* No evidence yet that multi-scale windows are needed: one wide window matched the narrow one. Not pursued further.

### 5.9 Indexed-reflection tokens (`matrix_night11{a,b}.yaml`; real v1, 666 train / 80 val structures with an indexed reference, seed 0)
New: `data.reflections` supplies, per structure, the reference reflections expanded to symmetry members (2θ,
intensity, and the sensitivity ∂ε_hkl/∂(ln a, ln b, ln c, α, β, γ)); `model.peak_source=reflections` uses them as H's
tokens; `data.reflections.symmetry_orbit` + `training.loss_symmetry=orbit_min` train and evaluate against the nearest
symmetry-equivalent label (the labelled value is kept as `<target>_label` in prediction files). The reference
structure (not the deformed one) is now a model input for these runs.

Val MAE ×1e-6, targets strain_a/b/c:

| model | per-axis, symmetry-aware | sorted | mean | dev | rms |
|---|---|---|---|---|---|
| H, stick tokens, orbit-min loss | 2350 | 1821 | 503 | 1739 | 1307 |
| H, indexed tokens **without** sensitivities, orbit-min loss | 2305 | 1388 | 334 | 1274 | 942 |
| H, indexed tokens + sensitivities, plain loss | 809 | 685 | 202 | 505 | 416 |
| H, indexed tokens + sensitivities, orbit-min loss | **734** | 640 | 232 | 453 | 386 |
| physics refinement (5.6), same samples | 312 | 228 | 99 | 164 | 155 |

* **Supported**: the missing ingredient for axis attribution is the direction each reflection probes. Adding the
  sensitivities cuts the per-axis error 3.2× (orthorhombic 2990 → 680, monoclinic 2689 → 588); indexed positions
  without sensitivities, or the symmetry-aware loss alone, do not help.
* The symmetry-aware loss matters where ambiguity exists: cubic 1358 → 576, trigonal 1085 → 862, hexagonal 804 →
  619; it is neutral-to-slightly-worse for systems without ambiguity (monoclinic 508 → 588; single seed).
* **Not solved**: the indexed H is still 2.4× worse than the physics baseline per axis, and its derived scalars
  (rms 386, dev 453) are worse than the scalar-trained H (238, 285). It overfits early (best epoch 51 of 250
  allowed). Next test (`matrix_night12`): a Bragg least-squares readout, i.e. per-reflection strain and confidence
  solved against the sensitivities, instead of pooling.

### 5.10 Bragg least-squares readout for the indexed H (`matrix_night12{a,b,c}.yaml`; real v1 validation, 80 structures / 2400 samples)
`model.readout=lsq`: every reflection token emits its own strain ε_r and log-confidence; the cell strains solve
(JᵀCJ + λI)x = JᵀCε with J the sensitivities; the pooled head adds a zero-initialised correction. 419k parameters.

Val MAE ×1e-6 (derived quantities computed from the three predicted axes):

| model | per-axis, sym-aware (median) | sorted | mean | dev | rms | samples with an axis error > 1e-3 |
|---|---|---|---|---|---|---|
| indexed H, pooled readout, seed 0 (`n11_Hhkl_axes`) | 734 (462) | 640 | 232 | 453 | 386 | 42.5 % |
| indexed H, pooled readout, seed 1 (`n12_Hhkl_axes`) | 744 (468) | 635 | 237 | 439 | 381 | 43.3 % |
| indexed H, LSQ readout, seed 0 (`n12_Hhkl_lsq_s0`) | **491** (247) | 410 | 133 | 295 | 249 | 17.1 % |
| indexed H, LSQ readout, seed 1 (`n12_Hhkl_lsq_s1`) | **495** (240) | 404 | 130 | 290 | 245 | 17.9 % |
| LSQ readout, no transformer layers (`n12_Hhkl_lsq_noattn`) | 632 (332) | 534 | 161 | 395 | 341 | 27.5 % |
| physics refinement (5.6), same samples | 312 (184) | 228 | 99 | 164 | 155 | 2.1 % |

* **Supported (2 seeds)**: structuring the readout as a Bragg least-squares solve cuts the per-axis error by 33 %
  (739 → 493) and removes the early overfitting (best epoch 227/245 of 250, vs 51/66 for pooling). Seed spread is
  ~1 %, so the difference is far outside noise.
* Attention between reflections still contributes: without the transformer layers the LSQ model is 28 % worse
  (632), so per-peak estimates need context (overlap resolution), not just a per-token regressor.
* The per-axis model now gives scalars as good as scalar-trained H: derived rms 245–249 vs 238 direct, mean
  130–133 vs 136, dev 290–295 vs 285 (5.7). One three-output model replaces the separate scalar models on v1.
* **Still 1.6× worse than the physics baseline**, and the gap has structure (sorted-axis MAE by largest |axis strain|):

  | max abs axis strain | n | LSQ-H (seed 0) | physics |
  |---|---|---|---|
  | 0 (unstrained) | 80 | 155 | 342 |
  | 0.01–0.2 % | 541 | 197 | 243 |
  | 0.2–0.5 % | 534 | 332 | 217 |
  | 0.5–1 % | 1245 | 553 | 220 |

  The network's error grows with strain (multiplicative), the refinement's is flat; the network is better only
  below ~0.2 %. Tail: p99 of the per-sample sorted error 2978 (LSQ-H) vs 773 (physics). Errors of the two are only
  moderately correlated (r = 0.42); the per-sample oracle of the two would give 175, a plain average 268 (worse
  than physics alone), so naive ensembling is not justified.
* Cost: LSQ-H trains in 40 min (peak 363 MB GPU) and infers thousands of patterns per second; the refinement
  needs no training but 1.8 s per pattern. Next: seed the refinement with LSQ-H's estimate and run only the local
  search (`--init-predictions`), which removes the 25³ coarse grid; tests whether a learned initialiser gives the
  refinement's accuracy at ~10 % of its cost.

### 5.11 Learned initialiser + local refinement (`scripts/physics_lattice_refine.py --init-predictions`; real v1 validation, same 2400 samples)
The refinement starts from LSQ-H's per-axis estimate (seed 0) and runs only the local 9³ grids; no coarse search.

| method | per-axis sym-aware (median) | sorted | mean | dev | rms | axis error > 1e-3 | p99 sorted | s / pattern |
|---|---|---|---|---|---|---|---|---|
| LSQ-H alone | 491 (247) | 410 | 133 | 295 | 249 | 17.1 % | 2978 | ~0.001 |
| full refinement (5.6) | 312 (184) | 228 | 99 | 164 | 155 | 2.1 % | 773 | 1.77 |
| LSQ-H → local refinement, first box ±0.2 %, 4 levels (`physics_refine_seeded_lsq_s0`) | 341 (186) | 250 | 109 | 177 | 161 | 3.3 % | 1793 | 0.033 |
| same, first box ±0.4 %, 5 levels (`..._h4`) | 333 (186) | 237 | 103 | 167 | 153 | 3.1 % | 1435 | 0.042 |

* **Supported**: a learned initialiser recovers nearly all of the refinement's accuracy (median identical, mean
  +7–9 %) at ~10× lower cost (corrected in 5.18: the 1.77 s of the full search was measured on a shared GPU;
  idle it is 0.35 s, against 0.034 s seeded). The residual gap is a tail: in 78 samples (3.3 %) the local search ends in a
  materially lower-score optimum than the full search (their sorted error 1492 vs 315); the seed was too far off.
  Doubling the first box recovers little, so the box size is not tuned further.
* The seeded search is *better* than the full search where the full search's objective has spurious maxima:
  unstrained samples 247 vs 342, tetragonal 237–276 vs 398. It is worse for triclinic (444–479 vs 331) and
  hexagonal (557–586 vs 457), where LSQ-H's own errors are largest (5.10).
* LSQ-H's error is concentrated: 10 of 80 structures (5 triclinic, 3 trigonal, 1 hexagonal, 1 orthorhombic)
  carry 37 % of its total error; per-structure median 307 vs 191 for the
  refinement; slope of prediction on label 0.96 (4 % shrinkage).
* Implication for v2: local/global hybrid in the sense "network proposes, physics refines" is justified by
  evidence; an H+G feature hybrid is not (no experiment supports it). With six cell parameters a grid search is
  infeasible (25⁶), so a learned initialiser is likely required, and the local step should become gradient-based.

## Session 5b (2026-12-09, later): queue reoriented to neural proposal + physics refinement
User redirect (relaying the groupmate): v2 initially targets the six deformed/initial lattice-parameter ratios
(a, b, c, α, β, γ); longer-term crystallite size, thermal vibration, preferred orientation, joint probabilistic and
conditional inference; all applied parameters kept in metadata; a verified representative v2 subset expected after
2026-12-14. Ordered priorities: (1) failure cases of seeded refinement, (2) multi-start / adaptive fallback,
(3) six-parameter readout + refinement, (4) probabilistic proposals vs simple baselines, (5) conditional inference
with known parameters, (6) H's peak extraction for v2 ranges, (7) modular support (more parameters, normalised
losses, uncertainty evaluation, v2 metadata ingestion, benchmarking). No more clean-RMS optimisation, redundant
heads or pretrained-transformer searches on v1 without a specific justification. v1 = development environment only.

Code: refinement functions moved to `src/simxrd_ml/physics/refine.py` (`refine`, `refine_adaptive`,
`pattern_score`, `calibrate_profile`); new `scripts/propose_refine_bench.py`, `scripts/seeded_failure_analysis.py`;
`scripts/physics_lattice_refine.py` gained multi-start (`--init-predictions A B`, `--random-starts`) and
`--escalate {none,full,wide}`.

### 5.12 Failure cases of the seeded refinement (`outputs/prod_v1/seeded_failures/`; real v1 validation, 2400 samples)
A sample "fails" when the seeded search ends with a score more than 1e-3 below the full search (78 samples, 3.3 %).

* **All 78 are initialisation failures**: the proposal is further from the full-search optimum than the local
  grids can travel (reach 0.27 % per axis; median proposal error of the 78: 0.47 %, of the rest: 0.044 %). **No
  case** of a better optimum within reach that the grids missed, so on v1 the local search itself is reliable.
* They are concentrated: 21 structures, 41 of 78 triclinic (7.6 % of triclinic samples), 14 orthorhombic, 14
  trigonal; three triclinic structures give 28. They have more peak overlap (intensity-weighted neighbours within
  0.3°: median 2.4 vs 1.4) and larger strain (max axis strain 0.88 % vs 0.51 %). Symmetry-orbit size is not a
  factor (median 1 in both groups).
* Proposal error (max axis, symmetry-aware): median 0.045 %, p90 0.14 %, p95 0.24 %, p99 0.78 %; 95.8 % of
  proposals are within reach of the label.
* Separate failure mode, **objective not search**: the full search has 101 samples (4.2 %) with a max-axis error
  above 0.1 %, and in all 101 its optimum scores *higher* than the label does. Its remaining error is the
  objective's (fixed reference intensities, banded empirical profile), not the search's. The seeded search has 137
  such samples: 78 objective-limited, 59 where the label scores higher than what it found.
* Detecting failures without labels (how many of the 78 fall in the flagged fraction): "result moved to the edge
  of the local box" flags 67 in the top 5 %; low score 51; disagreement between two proposal seeds 46 (70 in top
  20 %). Score alone is a poor predictor of proposal error (Spearman 0.08); two-seed disagreement is better (0.54).
* Offline fallback curve (escalate the lowest-score fraction to the full search, keep the higher score; cost =
  0.033 s + fraction × 1.77 s): 0 % → 341; 2 % → 313 (0.068 s); 5 % → 304 (0.12 s); 10 % → 297 (0.21 s);
  100 % → 306. Escalating a few percent matches or beats the full search because the seeded result is better on
  unstrained and tetragonal samples (5.11).

### 5.13 Seed replicate of the 7-head vs rms-only comparison (`matrix_night13{a,b}.yaml`; real v1 validation, 3000 samples)
Val MAE ×1e-6 for strain_rms, seeds 0 / 1 / 2: 7-head H 211 / 211 / 210; rms-only H 229 / 229 / 229. **Supported
(3 seeds)**: training the redundant quantities jointly improves rms by 8 %, far outside the seed spread (±1).
Other heads of the 7-head model across seeds: mean 141 / 145 / 139, dev 252 / 249 / 246, sorted axes 391 / 396 / 385.
Not pursued further (redirect: no more scalar or redundant-head optimisation); the finding that matters for v2 is
that auxiliary physically related targets help, which the six-ratio model gets by construction.

### 5.14 Six lattice-parameter ratios and known parameters (`scripts/cell_refine6.py`, `outputs/prod_v1/cell_refine6/*_sub`; real v1 validation, 400-sample subset = every 6th sample of 80 structures)
Cross-entropy refinement seeded by LSQ-H (seed 0), parametrised directly in the v2 targets (deformed/initial ratios
of a, b, c, α, β, γ; cells with an impossible geometry are rejected). v1 has no angle change, so this measures the
**cost of freeing the angles**, not accuracy on sheared cells. MAE ×1e-6 of the ratios, symmetry-aware:

| refined | known (held at label) | axis ratios (median) | angle ratios | axis error > 1e-3 |
|---|---|---|---|---|
| a, b, c | angles by construction | 279 (197) | – | 2.0 % |
| all six, 3840 renders | – | 307 (196) | 219 (0.021°) | 3.25 % |
| all six, 14336 renders | – | 293 (196) | 220 (0.021°) | 2.75 % |
| all six parametrised, angles given | α, β, γ | 265 (196) | – | 1.25 % |
| a, b | c | 191 (121) over all three axes | – | 2.0 % |
| c | a, b | 86 (57) over all three axes; 258 on c alone | – | 0.25 % |

* Freeing the angles costs 5–10 % in mean axis error and nothing in the median; the angles come back within
  0.02° of "unchanged". A larger search population closes half of the gap, so part of it is search, part is the
  genuinely weaker constraint.
* Known parameters help as expected: with two axes known the third is found to 258 (vs ~280–300 per axis
  unconditioned). Holding a parameter fixed needs no retraining: the refinement takes it as a constraint.
* Caveat: a known value is given in the labelled axis description; where symmetry allows several descriptions the
  proposal may be in another one (the `_label` columns show this), which a conditional *proposal* model would fix.
* Timings in these files (0.34–0.99 s) were taken with four jobs sharing the GPU and are not benchmark numbers.

### 5.15 Multi-start and adaptive fallback (`outputs/prod_v1/refine_strategies/`, timings `outputs/prod_v1/refine_timing_idle/`; real v1 validation, 2400 samples, proposal = LSQ-H seed 0)
Val MAE ×1e-6. "Worse than full" = samples whose final score is > 1e-3 below the full search's. Seconds per
pattern on the otherwise idle DGX GPU (per-sample Python loop, no batching across samples).

| strategy | per-axis sym-aware (median) | sorted | rms | mean axis error > 1e-3 | p99 sorted | worse than full | escalated | s / pattern |
|---|---|---|---|---|---|---|---|---|
| proposal only (LSQ-H) | 491 (247) | 410 | 249 | 8.8 % | 2978 | – | – | 0.0002–0.0005 |
| single start | 341 (186) | 250 | 161 | 3.3 % | 1793 | 78 | – | 0.034 |
| 2 starts: two proposal seeds | 336 (186) | 237 | 151 | 2.8 % | 1227 | 53 | – | 0.068 |
| 5 starts: proposal + 4 random, σ 0.2 % | 330 (187) | 240 | 156 | 2.8 % | 1447 | 51 | – | 0.169 |
| 5 starts: proposal + 4 random, σ 0.4 % | 330 (186) | 238 | 153 | 2.8 % | 1214 | 55 | – | – |
| single start, escalate to ±0.8 % search around the proposal | **299** (184) | 220 | 138 | 1.8 % | 759 | 24 | 4.1 % | 0.042 |
| single start, escalate to the full search | 302 (184) | 217 | 137 | 1.8 % | 683 | 14 | 4.1 % | 0.047 |
| 2 proposal seeds + escalate ±0.8 % | 292 (184) | 220 | 140 | 1.8 % | 759 | 16 | 11.1 % | – |
| full search (5.6) | 312 (184) | 228 | 155 | 2.1 % | 773 | 0 | – | 0.348 (540 samples of 20 structures) |

* **Supported**: escalating only when the local search ends at the edge of its box (no label, no tuned
  threshold: 90 % of the geometric reach) beats the full search on every metric (299–302 vs 312; rms 137 vs 155)
  at ~1/8 of its cost (0.042–0.047 s vs 0.35 s, idle GPU), with 4.1 % of samples escalated. It is better than the full search because the seeded
  result avoids some of the full search's objective-driven errors (5.11, 5.12) and the higher score is kept only
  when escalation is triggered.
* **Refuted as a remedy**: random multi-start and a second proposal seed remove only a third of the failures
  (78 → 51–55) at 2–5× the cost; isotropic perturbations rarely land in the right basin when the proposal is
  0.5 % off. Detection + a wider deterministic search is far more efficient than more starts.
* Escalating around the proposal (±0.8 %, 17³ grid) is as accurate as escalating to the global search, which is
  what matters for v2 where no global grid exists.

### 5.16 Robustness, throughput, memory (`scripts/propose_refine_bench.py`, `outputs/prod_v1/propose_refine_bench/`; real v1 validation)
One measured-side corruption at a time, same corrupted patterns for all methods; proposal and proposal+local on
all 2400 samples, the full search on a fixed 400-sample subset (every 6th sample per structure). Per-axis
symmetry-aware MAE ×1e-6 (subset columns in brackets for comparison with the full search; clean full-search
subset value from `outputs/prod_v1/physics_refine/`). No model was trained with any corruption.

| case | proposal | proposal + local | subset: proposal + local | subset: full |
|---|---|---|---|---|
| clean | 491 | 341 | 305 | 275 |
| noise 0.5 % / 1 % / 2 % of max | 504 / 539 / 642 | 349 / 361 / 384 | 296 / 292 / 308 | – / – / 281 |
| Poisson, 10⁴ / 10³ counts at max | 491 / 495 | 343 / 341 | 304 / 301 | – / 282 |
| background 2 % / 10 % | 644 / 1769 | 355 / 798 | 306 / 711 | – / 399 |
| zero shift 0.01° / 0.02° / 0.05° | 536 / 659 / 1210 | 417 / 556 / 1100 | 380 / 519 / 1047 | – / 473 / 1003 |
| extra broadening σ 0.05° / 0.1° | 584 / 1204 | 411 / 710 | 363 / 675 | – / 683 |
| impurity peaks 2 % / 10 % | 503 / 538 | 348 / 366 | 314 / 340 | – / 281 |

* The refinement absorbs most of the proposal's fragility: noise 2 % costs the proposal +31 % but the refined
  result +13 %; background 2 % +31 % vs +4 %. Noise, shot noise and impurity peaks barely affect either refinement.
* **Shared weaknesses, i.e. missing nuisance parameters in the forward model**: a zero shift of 0.02° costs the
  full search +72 % and 0.05° makes every method useless (~1000); 10 % background and 0.1° extra broadening hurt
  all methods. v2 has zero shift, background and size broadening, so the refinement must fit them (zero shift
  and a profile width as free nuisance parameters, background subtraction); a strain-only objective will not
  transfer. This is the main robustness finding.
* At a 10 % background the full search is much better than the seeded one (399 vs 711) because the *proposal*
  collapses (1769): the network needs background augmentation or subtraction, the objective less so.
* Throughput and memory (idle GPU unless stated): proposal 0.2–0.5 ms per pattern in batches of 256, 592 MB peak;
  seeded local refinement 0.034 s, 412 MB; full search 0.348 s, 561 MB. Model: 419k parameters, 40 min training.
  The benchmark's own timing columns were measured with other jobs on the GPU and are not quoted.

### 5.17 Simple uncertainty for the proposal (exploratory; real v1 validation, LSQ-H seeds 0 and 1)
The LSQ readout now also returns the classical least-squares covariance (`out["lsq_var"]`: weighted residual
variance × inverse normal matrix; no extra parameters, not used in any loss).

* Ranking of per-sample error (Spearman with the max-axis error): LSQ covariance 0.39, disagreement of two seeds
  0.54, both combined 0.55, refinement score 0.08.
* Calibration (one scalar fitted on the other half of the validation structures, factor ≈ 2.0): coverage of
  1 / 2 / 3 σ is 65 % / 86 % / 92 % (Gaussian: 68 / 95 / 99.7): fine in the core, heavy-tailed where it matters.
* Of the 100 proposals beyond the local reach, the top-10 % most uncertain samples contain 65 (LSQ covariance)
  or 64 (seed disagreement); the box-edge test of 5.15 finds 67 of 78 failures in 5 %, after the fact.
* Open: a trained heteroscedastic (NLL) proposal and uncertainty-scaled search boxes; these matter mostly for six
  parameters, where "escalate to a global grid" does not exist.

### 5.18 Timing correction and fitted nuisance parameters (`outputs/prod_v1/refine_timing_idle/`, `outputs/prod_v1/cell_refine6_nuisance/`)
**Correction**: the full search's 1.77–1.8 s per pattern (5.5, 5.6, 5.11) was measured while training jobs
shared the GPU. On an idle GPU it is 0.348 s (540 samples of 20 structures, per-axis 319 on those). The seeded
refinement is therefore ~10× faster than the full search (0.034 s), not 42–54×, and edge-triggered escalation ~8×
(0.042–0.047 s). The fallback-cost estimates in 5.12 used 1.77 s and overstate the cost of escalation. Accuracy
numbers are unaffected.

**Nuisance parameters** (real v1 validation, 400-sample subset, cross-entropy refinement of a, b, c seeded by the
LSQ-H proposal *computed on the same corrupted pattern*; ~0.05 s per pattern idle). The forward model gained
`zero_shift` (all reflections moved by a common 2θ offset) and `broaden` (extra Gaussian width), fitted jointly
with the cell. Axis-ratio MAE ×1e-6, symmetry-aware (median):

| pattern | nothing fitted | zero shift fitted | broadening fitted | both fitted |
|---|---|---|---|---|
| clean | 279 (197) | 353 (267) | – | 348 (267) |
| zero shift 0.02° | 502 (435) | 344 (259) | – | – |
| zero shift 0.05° | 1037 (995) | 358 (268); 344 (254) with a wider search | – | – |
| extra broadening σ 0.1° | 637 (377) | – | 394 (268) | 401 (295) |

* **Supported**: fitting the nuisance parameter removes the failure. With a fitted zero shift the error is ~350
  whatever the true shift (0, 0.02°, 0.05°); the fitted shift averages 0.021° and 0.042–0.050° for true 0.02°
  and 0.05°. A fitted width cuts the broadening error from 637 to 394 (recovered |σ| ≈ 0.098°).
* **Identifiability cost, quantified**: freeing the zero shift on clean data raises the axis error by 26 %
  (279 → 353, median 197 → 267), and the fitted shift scatters by ±0.017° around a true value of 0. A zero shift
  and a lattice strain are partly degenerate over 10–80° 2θ (Δ2θ = const vs ∝ tan θ). For v2 this argues for
  *conditional* inference: if the instrument's zero shift is known from metadata or a standard, hold it fixed.
* Background is not yet a fitted or removed component; at 10 % it is the proposal that fails (5.16).

### 5.19 Proposal with a v2-sized token window (`matrix_night14.yaml`, `n14_Hhkl_lsq_win5`; real v1 validation, seed 0; not a v2 result)
LSQ-H with the token window widened from ±2 % to ±5 % (v2's axial range), same 129 samples per token:
per-axis 534 (median 277), rms 284, against 491 / 495 (247 / 240), 249 / 245 for the ±2 % window (two seeds).
Proposals beyond the local reach: 5.2 % vs 4.2–4.6 %. **Cost of the wider window: +8 %** (single seed, but the
seed spread is ~1 %), i.e. the proposal survives the v2 range with a modest loss from 2.5× coarser sampling; a
finer-sampled wide window (257 samples) is the obvious remedy if this matters on v2. Peak splitting, shear and
size broadening at that range remain untested without v2 data.

## Session 6 (2026-12-15, DGX Spark): Production DB v2 representative subset arrived

Data: `Production_v2_Representative_Subset.zip` (SHA256 `c6d9358f…` verified), extracted unchanged to
`data/production_v2_subset/Production_v2_Representative_Subset/` (git-ignored). 256 structures × 33 = 8448 perturbed
patterns, no split assigned. The package's own `--verify` (280 files) and `check_pairs.py` pass.
**Everything labelled "v2 subset" below is production data; everything labelled "simulated" is our re-implementation.**

### 6.0 Facts established before any training (scripts in this section are being moved into `scripts/`)
* **Actual v2 parameters differ from what was relayed in Session 5**: shear coefficients are small (uniform within a
  per-sample bound of 0.001–0.003), so cell angles change by ≲ 0.3–1° (mean |ratio − 1| ≈ 0.0010–0.0013) while axis ratios
  change by ±5 % (mean 0.0198). Zero shift is an integer number of bins in ±0.1°. Size 8–50 nm. Noise is uniform
  (0.3–2 % of the maximum), background 1–5 %, per-reflection orientation factors clipped N(1, 0.2) to ±(0.04–0.16).
* **The v2 forward model is reproduced exactly.** Rebuilding patterns from the stored per-peak traces with
  pysimxrd 1.0.0's profile code leaves a residual equal to the specified uniform noise (std and maximum bound) for
  8 of 8 samples checked. Geometry enters as L 460–540, H 47–53, S 23–27 mm (v1 used L/10).
* **Leak in the v2 data, reported to the generator's author as an action item**: the zero shift is applied with zero
  fill, so the count of exactly-zero bins at the pattern edges gives the shift exactly (8448/8448 samples). No
  measured pattern has this. All models here see patterns with 5 bins masked at each edge.
* 4 subset structures occur in v1 (3 in v1 train, 1 in v1 test: mp-1163).

### 6.1 Pre-registered plan (2026-12-15, before any training on v2)
* **Split** (`configs/data/production_v2_subset_split.csv`, structure-level, stratified by crystal system, seed
  20261215): 160 train / 48 val / 48 test. v1-train overlaps forced into train, the v1-test overlap into test. The
  test split is sealed; it is evaluated once, after finalists are named here and the user agrees.
* **Metrics**: MAE ×1e-6 of the six ratios, reported for lengths (a, b, c) and angles (α, β, γ) separately,
  (i) as labelled and (ii) against the nearest symmetry-equivalent label; structure-level bootstrap CIs.
  Reference: "no change" predicts 1.0 (lengths ≈ 19 800, angles ≈ 1 150 over the whole subset).
* **Z. Zero-shot**: v1-trained models on v2 val. **B. Subset-only baselines**: two-pattern models (Model C architecture, G)
  and the indexed LSQ model trained on the 160 train structures. **S. Simulator**: GPU re-implementation, validated
  against the real subset patterns. **L. Large-pool training**: same architectures trained on simulated patterns
  from many MP structures (v1 test and every v2 val/test composition excluded), evaluated on real v2 val.
  **R. Refinement**: differentiable whole-pattern fit seeded by the network, with nuisance parameters, and the
  accuracy limit it implies. **P.** Size / thermal / texture targets, uncertainty and conditional inference.

**Metric clarification (2026-12-15, after looking at 212 fits of TRAIN structures, before any refined validation
result):** "nearest" in (ii) had not been defined. First implementation: distance with lengths and angles divided by their
prior sd, which weights angles ~10x more than lengths and matched swapped axes wrongly (exact symmetry equivalents were
counted as errors). Now: smallest Frobenius norm of the strain-tensor difference, all six ratios from one equivalent. One
scorer for every model, `scripts/v2_summarize.py`: `sym` = exact symmetry (main metric), `labelled`, and `near` =
near-symmetry (0.1 A, secondary; shows how much of the error is axis ambiguity). The first proposer run trained with the
old matching was stopped at ~2000 steps and kept as `outputs/v2/proposer/p1_aborted_metric_bug`.

### 6.2 Zero-shot and subset-only baselines (real v2 subset, validation: 48 structures, 1584 patterns)
Files: `outputs/v2/zero_shot/`, `outputs/prod_v1n/*/predictions_val_v2subset_zeroshot.csv`, `outputs/v2/subset_only/`.
MAE ×1e-6 (`scripts/v2_summarize.py`). "Constant" = best constant guess.

| model | trained on | strain_rms | lengths, `sym` | lengths, labelled | angles, `sym` |
|---|---|---|---|---|---|
| constant | – | 6443 | – | 20165 | 1109 (labelled) |
| Model C checkpoint (collaborator) | v1 | 11110 | – | – | – |
| G w256 / H base | v1 | 14060 / 14012 | – | – | – |
| indexed LSQ-H (±2 % window) | v1 | – | 17142 [16337, 17830] | 19154 | – |
| indexed LSQ-H (±5 % window) | v1 | – | 16260 [15488, 16906] | 18313 | – |
| Model C architecture | 160 v2 structures | 5705 | – | – | – |
| G w256 | 160 v2 structures | 2465 | 15856 [15466, 16200] | 16202 | 1160 |
| independent paired CNN | 160 v2 structures | – | 17617 [16969, 18214] | 18602 | 1133 |
| indexed LSQ-H (±6 % window) | 160 v2 structures | – | **9572 [8616, 10461]** | 10921 | – |

(`outputs/v2/summary_baselines.csv`.)
* **v1 models do not transfer to v2** (R² ≤ 0.04, rms models worse than a constant).
* Two-pattern models trained on 160 structures learn the rms partly and the individual axes hardly; no model
  trained on the subset alone learns the angles (single seed each).

### 6.3 GPU re-implementation of the v2 generator (`src/simxrd_ml/simulation/v2_{crystal,torch}.py`)
`scripts/v2_validate_simulator.py`, `outputs/v2/simulator_validation/report.json`, 1056 real subset patterns rendered
from their stored parameters: residual / specified noise sd = 1.01 median, 1.08 (95th pct), one outlier 7.9; rms
model error < 0.12 % of the pattern maximum for 99 %. Ideal channel cosine ≥ 0.99999. ~3700 patterns/s (GB10).
**Generator artefacts found on the way (to be reported to its author before the full v2 production is used):**
1. Zero-shift fill reveals the shift exactly (6.0).
2. pysimxrd `map_int`: for reflections at 2θ = 29.9–30.0° and 39.7–40.4° floating-point ties leave single bins of
   the peak unwritten (up to ~140 holes per peak; worst case 90 % of the peak height missing in a bin).
3. pysimxrd `combined_peak`: four `mode='same'` convolutions on an even-length local grid shift peaks by +0.06° 2θ; the
   grid length is even for 76–100 % of peaks and odd (no shift) for the rest, decided by floating-point rounding of
   `np.arange`. Peaks of one pattern are therefore displaced inconsistently by 0.06° (0.1 % strain at 2θ = 60°).

### 6.4 Cell proposer + refinement (in progress, started 2026-12-15 04:38)
* **Structure pool** `data/v2_sim_pool` (`scripts/build_v2_structure_pool.py`): 39 707 Materials Project crystals from the
  cached public release; ids and reduced formulas of all v1/v2 validation and test structures excluded.
* **Proposer** (`models/v2_proposer.py`, `scripts/v2_train_proposer.py`; 10.0 M parameters): one token per indexed
  reflection; three render-and-compare stages with narrowing windows (±6.5 / 2 / 0.8 %); per-reflection strains feed a
  Bayesian least-squares solve for the cell and the zero shift. Trained on simulated patterns only, selected on real v2 val.
* **Refinement** (`physics/refine_v2.py`): fit of the v2 forward model with the random orientation factors and the
  grid-rounding jitter marginalised. chi2 at the true parameters 0.94 (median, 129 train patterns) = the noise model is right.
  The exact grid rounding is deliberately NOT fitted: it is a needle at the true cell that exists in no measurement.
* **Several solutions** (`physics/cell_modes.py`): near-equivalent axis assignments are fitted and returned with posterior
  probabilities. **Conditional inference**: `scripts/v2_propose_refine.py --known size zero_shift ...`.
* Queue: `p1` (40 000 steps, all 39 707 crystals), then the data ablation with 12 000 steps each: `a_real160` (real subset train
  split only), `a_sim160`, `a_sim1000`, `a_sim6000`, `a_sim39707`.
* **Throughput (GB10, measured 2026-12-15 06:30-06:50)**: one training run saturates the GPU (4.65 steps/s alone, 4.69 in total with
  two runs side by side), so training runs go one after the other. The refinement runs on CPU cores instead
  (`v2_propose_refine.py --workers 18`): 16 processes are about as fast as the GPU and agree with it (76 train patterns: same
  solution in 98.7 %).
* **Caveat for every refinement number**: the refinement uses the same physics as the generator. It shows what the v2
  patterns contain, not what would be reached on measured patterns.

### 6.5 Main result on real v2 validation (2026-12-15; 48 structures, 1584 patterns; test split untouched)
Files: `outputs/v2/proposer/p1` (checkpoint selected on this validation split, step 32 000), `outputs/v2/refined/p1`,
`outputs/v2/summary_p1.csv`. MAE x1e-6, structure-bootstrap 95 % CI, one seed.

| method | lengths `sym` | median | all 3 lengths within 0.1 % | angles `sym` | lengths labelled | lengths `near` |
|---|---|---|---|---|---|---|
| indexed LSQ-H, 160 real structures (6.2) | 9572 [8616, 10461] | 6566 | 0.1 % | – | 10921 | 9220 |
| proposer p1 | 1221 [601, 1973] | 188 | 87.4 % | 432 [383, 486] | 5398 | 800 |
| **proposer p1 + refinement** | **746 [330, 1234]** | **150** | **93.2 %** | **330 [287, 384]** | 4994 | 564 |

* The labelled error stays near 5000 because exactly equivalent axes cannot be told apart from a pattern (any method).
* Other parameters from the same fit: crystallite size MAE 0.20 nm (R2 0.999; constant guess 10.6), thermal displacement
  0.0102 A (R2 0.91; constant 0.042), zero shift 0.0096 deg (R2 0.95; constant 0.055).
* Solutions with probabilities: top solution correct 93.9 %, true cell among the listed 98.5 %. Where the reported
  probability is >= 0.999 (1294 patterns) 98.7 % are correct; at 0.95-0.999 (31 patterns) only 84 %.
* Failures: 62 patterns have a length error > 0.3 %, in 12 structures, 40 of them in three (Al24CrMn, Dy4Tc8,
  Ca2Fe5Mn3O24Sr6); 82 % of them are flagged by a probability < 0.95 (13.7 % of correct patterns are flagged too).
  chi2 does not flag them (median 0.9 for right and wrong cells).
* The quoted uncertainties are too small: 54 % of length errors are within 1 sd and 84 % within 2 sd (68 / 95 expected).
* strain_rms on the same patterns (`outputs/v2/summary_strain_rms_val.csv`, computed ad hoc from the prediction files; MAE x1e-6):
  p1 + refinement 128, p1 207 (both derived from the predicted lengths), G w256 retrained 2465, Model C architecture retrained
  5705, constant 6443, LSQ-H retrained 6468 (derived from lengths), Model C checkpoint 11110, H / G trained on v1 14012 / 14060.
* Illustrated explainer for the user (private page, published 2026-12-15; not in this repository).
  Its ablation numbers are interim (`a_real160` at step 11 000); update it when the queue in 6.4 is done.
