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
