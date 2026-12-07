# PROGRESS — SimXRD Physical ML

Living status file. Update after every milestone so work can be resumed after interruption.
Legend: `[x]` done and tested · `[~]` partially done · `[ ]` pending · `[!]` blocked (reason given)

## Session context (2026-12-07, Claude Code cloud session)

* Hardware inspected: 4 vCPU x86_64, 15 GB RAM, **no GPU** (no `nvidia-smi`), ~60 GB free disk.
* Python 3.12 venv (`.venv/`) created with `uv`. `download.pytorch.org` is blocked by the proxy, so
  torch 2.15.0 was installed from PyPI (CUDA 13.2 build, runs on CPU here).
* Upstream `atomicarchitects/bispectrum-xrd-ml` reachable; pinned to commit
  `54348893752c14f2a05924ba4bbfd7f26f50a534` (2026-11-11).
* Zenodo record 24091709 reachable; `main.tar` (1.32 GB, 8 dense checkpoints) downloadable.
* Production DB v1 **arrays are not available** in this session. Its metadata CSVs and manifest
  are present (`references/production_db_v1_metadata/`) and are used for schema validation.
* Collaborator Model C **checkpoint is not available** (`runs/` directory was not shared).
* COD (crystallography.net) blocked; synthetic structures come from pymatgen-bundled Materials
  Project test structures plus programmatically constructed prototypes (labelled as such).

## Implementation plan (ordered milestones with completion criteria)

### M0 Foundation
- [x] Inspect repo, references, upstream source, paper, Zenodo listing, compute environment.
- [x] Move collaborator files (unchanged, `git mv`) to `references/model_c/` and dataset
      metadata to `references/production_db_v1_metadata/`.
- [ ] `pyproject.toml`, package skeleton, `.gitignore`, `CLAUDE.md`.
  *Criteria*: `pip install -e .[dev]` works; `pytest` collects.

### M1 Upstream + checkpoints (P0)
- [ ] Pinned upstream source fetcher (commit + SHA256 of `training/model.py`), import shim.
- [ ] Checkpoint registry (8 `main/` variants), SHA256 verification against Zenodo `SHA256SUMS`,
      safe tar extraction, offline operation, strict state-dict loading.
- [ ] Independent verification of checkpoint facts (param counts, active params, shapes, grid,
      normalization) → `docs/RESEARCH_BACKGROUND.md` + `outputs/checkpoint_reports/`.
  *Criteria*: strict load of all 8 variants; extracted forward == upstream forward (tests).

### M2 Encoder wrapper + feature extraction (P0)
- [ ] `PretrainedXRDEncoder`: tokens/pooled/bispectrum/intermediate layers, random-init option,
      trainability presets, frozen ⇒ eval mode.
  *Criteria*: equivalence test vs upstream `model(x)`; gradient/freeze tests.

### M3 Preprocessing (P0)
- [ ] Arbitrary angular grids, linear/PCHIP resampling, coverage masks, fill policy,
      max-normalization, upstream z-score, wavelength conversion via d-spacing, torch batching.
  *Criteria*: endpoint/exactness/peak-position/missing-coverage/nonfinite/unsorted tests.

### M4 Data (P1)
- [ ] Physics: lattice-derived axis strains, RMS, Green–Lagrange tensor; Bragg shift relation.
- [ ] Production DB v1 adapter (mmap, validation, split checks, manifest hashes, label recompute).
- [ ] Generic paired dataset interface + target specification (names, units, scaling, masks).
- [ ] Synthetic generator (7 crystal systems, deformation modes, grids, broadening, noise) +
      Production-schema fixtures.
  *Criteria*: validation passes on real metadata CSVs; fixture round-trip; label tests.

### M5 Models (P0–P2)
- [ ] Registry; A (pooled fusion), D1 (token fusion), D2 (local cross-attn), G (raw-window /
      paired CNN), collaborator Model A/C adapters (exact reference classes, loaded from
      `references/`), independent paired CNN.
- [ ] B (early fusion), C (bispectrum), D3 (global x-attn), E (multilevel), F (hybrid).
- [ ] Heads: deterministic (nonnegative / signed), Gaussian (mean+variance).
  *Criteria*: shape tests, identical-pair behaviour, gradient flow, locality tests.

### M6 Training / evaluation (P1)
- [ ] Config-driven trainer: param groups, warmup+cosine, clipping, accumulation, AMP (bf16),
      early stopping on validation only, atomic checkpoints, resume, explicit `--evaluate-test`.
- [ ] Metrics (MAE/RMSE/R²/per-structure/macro/per-system/per-mode/bands/zero), grouped
      bootstrap CIs, raw prediction files, plots.
- [ ] Feature cache (unique-ideal reuse, provenance hashes, atomic/resumable shards, rejects
      incompatible caches).
  *Criteria*: smoke training end-to-end; resume reproduces; cached == uncached predictions.

### M7 Physical baselines (P1)
- [ ] Mean/median, global & regional alignment, peak matching, Bragg fit, ridge on features.

### M8 Experiments (P3)
- [ ] Synthetic dev dataset (CPU-sized) → smoke runs: baselines, frozen pretrained vs random,
      A/D1/D2/G, layer-wise probes, sensitivity analysis. Results → `docs/PRELIMINARY_RESULTS.md`.

### M9 DGX deployment (P4)
- [ ] `setup_env.sh`, `doctor.py`, `profile.py`, DGX configs, experiment matrix, docs.

### M10 Docs + CI + final review
- [ ] All docs listed in the task; CPU CI workflow; lint; full test run; final commit/push.

## Outstanding blockers
* Production DB v1 arrays (`*.npy`) — not provided. Adapter tested on fixtures + real metadata.
* Collaborator Model C checkpoint `best_model.pt` — not provided. Loader implemented, untested
  against real weights.
* No GPU — CUDA/BF16/DGX paths implemented but **not executed**.
