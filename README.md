# SimXRD Physical ML

Transfer learning and physics-informed machine learning for estimating physical parameters from **paired**
ideal and perturbed powder X-ray diffraction patterns, built on the pretrained bispectrum XRD transformer of
Hofgard et al. (2026) ([code](https://github.com/atomicarchitects/bispectrum-xrd-ml),
[weights](https://zenodo.org/records/24091709)). Immediate target: scalar lattice-axis **strain RMS**.
Designed for axis strains, strain tensors, crystallite size, microstrain, texture and calibrated
uncertainty. Target hardware: NVIDIA DGX Spark (native install, no Docker).

> **Status (2026-12-07).** The pipeline is implemented and tested on CPU with synthetic data. **No Production
> DB result and no GPU/DGX measurement exists yet**: the arrays and the hardware were not available in the
> development environment. See `docs/PRELIMINARY_RESULTS.md` for what the CPU smoke studies show, and
> `docs/LIMITATIONS.md` for what they don't.

## What is here

* **Verified pretrained backbone.** A checkpoint manager for all 8 released variants, with pinned SHA256,
  safe extraction, strict loading and offline operation. The wrapped encoder reproduces the upstream forward
  bit-exactly and exposes every layer (`docs/RESEARCH_BACKGROUND.md`).
* **Grid adaptation.** Production data is 10–79.98° at 0.02°; the model was pretrained on 5–89.99° at
  0.01°. Four working methods share one exact physical-token definition: G-A full-grid fill, G-B
  observed-range tokens, G-C coverage masking, and G-D a native 0.02° tokenizer that is weight-folded to
  equal G-B at initialization. There is also a naive control (G-D0) and a grid-independent window sampler
  (G-E). See `docs/ARCHITECTURES.md` §2.
* **Paired models A–G**, an independent paired CNN, an exact wrapper for the collaborator's Model A/C,
  probabilistic heads and multi-target specs.
* **Label-free physical baselines**: Bragg-warp correlation scan, peak matching, Bragg-law fit, and ridge
  regression on 23 features.
* **Training and evaluation**: validation-only model selection, gated test evaluation, resume, bf16
  autocast, a provenance-keyed frozen-feature cache, structure-level bootstrap CIs and paired comparisons.
* **Analysis**: layer-wise sensitivity and linear probes, profiling, result aggregation and plots.
* **Data**: a Production-DB-v1-compatible loader (memory-mapped, in place, root or `merged/`), validation
  and leakage audits including **pretraining overlap**, and a synthetic generator including a controlled
  **four-grid study**.

## Quick start (CPU)

```bash
bash scripts/setup_env.sh --cpu          # or: uv venv && uv pip install torch && uv pip install -e ".[dev,sim]"
source .venv/bin/activate
python scripts/fetch_pretrained.py       # pinned upstream source + mpfull_aug_bispec (≈1.3 GB download)
python scripts/doctor.py
python -m pytest -q                      # pretrained/cuda tests skip automatically when assets are missing

# synthetic four-grid data (needs pymatgen: the [sim] extra), physical baselines, a smoke matrix, summary
python scripts/generate_synthetic_dataset.py --config configs/data/synthetic_grid_study.yaml --out data/grid_study --workers 4
python scripts/run_baselines.py --data data/grid_study/r10-80_s0.02 --out outputs/smoke/baselines
python scripts/run_experiments.py --matrix configs/experiments/matrix_cpu_smoke.yaml --group arch
python scripts/analyze_layers.py --data data/grid_study/r10-80_s0.02 --out outputs/smoke/layerwise
python scripts/summarize_results.py --root outputs/smoke
```

Production DB v1 (data transferred separately; point at it in place):

```bash
export SIMXRD_PRODUCTION_V1_ROOT=/data/SimXRD_dataset_v1      # the 7 files, or a parent containing merged/
python scripts/validate_dataset.py --root "$SIMXRD_PRODUCTION_V1_ROOT" --profile production_v1
python scripts/train.py --config configs/experiments/prod_v1_base.yaml run.name=d1_block9
```

DGX Spark: follow `docs/DGX_SETUP.md`.

## Layout

```
src/simxrd_ml/
  backbones/   upstream.py (pinned source), checkpoints.py, encoder.py, grid_adapters.py
  preprocessing/ grid.py (grids, resampling, wavelength), pipeline.py (upstream-exact normalization)
  physics/     strain.py (labels, tensors), bragg.py, alignment.py (label-free pair features)
  data/        paired.py (loader), schema.py (targets), validation.py, simulate.py, synthetic.py
  models/      paired_transformer.py (A–E), baselines_nn.py (F, G, CNNs, collaborator), heads.py, registry.py
  training/    trainer.py, feature_cache.py
  evaluation/  metrics.py, baselines.py, layerwise.py
scripts/       setup_env.sh, fetch_pretrained, doctor, inspect_checkpoint, validate_dataset,
               generate_synthetic_dataset, cache_features, train, evaluate, run_baselines, analyze_layers,
               run_experiments, profile, summarize_results
configs/       data/, training/, experiments/ (single runs and experiment matrices)
references/    collaborator Model C code (unmodified), Production DB v1 metadata, paper PDF
docs/          RESEARCH_BACKGROUND, ARCHITECTURES, DATA_FORMAT, EXPERIMENT_PROTOCOL, PRELIMINARY_RESULTS,
               DGX_SETUP, SCALABILITY, LIMITATIONS, NEXT_STEPS
```

Not in git (see `.gitignore`): `data/`, `checkpoints/`, `downloads/`, `cache/`, `outputs/`, `third_party/`.
Everything there is regenerated by the scripts.

## Rules this codebase enforces

* Test data never drives selection: `run.evaluate_test` defaults to false, and `evaluate.py --split test`
  requires `--confirm-test`.
* Only hash-verified author checkpoints are loaded, and state dicts are loaded strictly.
* `run.device: cuda` never silently falls back to CPU.
* Synthetic results always carry their provenance. The collaborator's Model C is never claimed as
  reproduced without its weights.

## Licences and attribution

This repository has no licence file yet: choosing one is the owners' decision.
The upstream model code is MIT-licensed (© its authors). It is fetched at a pinned commit into
`third_party/` with its `LICENSE` and is not vendored into this repository. Checkpoints are from Zenodo
record 24091709. Please cite Hofgard et al., *Learning lattice parameters from powder X-ray diffraction data
using invariants*, Acta Cryst. A (2027). The collaborator's Model C code in `references/model_c/` is kept
unmodified for reference.
