# CLAUDE.md: working on simxrd-physical-ml

Read `PROGRESS.md` first: it is the living status file (what is done, what was decided on which evidence,
what is pending). Update it after every milestone.

## Commands

```bash
source .venv/bin/activate                       # created by scripts/setup_env.sh
ruff check src scripts tests                    # lint (CI runs this)
python -m pytest -q                             # all tests; `pretrained`/`upstream`/`cuda`/`sim` skip if assets missing
python -m pytest -q -m "not slow"               # fast subset
python scripts/doctor.py                        # environment report
python scripts/train.py --config <cfg> key.sub=value ...    # one run (dotted overrides)
python scripts/run_experiments.py --matrix <matrix.yaml> [--group g] [--dry-run]
python scripts/summarize_results.py --root outputs/<dir>
```

## Hard rules

* **Test split**: never used for selection. Do not set `run.evaluate_test=true` in matrices. Confirmatory test
  evaluation happens only through `scripts/evaluate.py --split test --confirm-test` for finalists fixed in
  `PROGRESS.md` beforehand.
* **No fabricated results.** Every number in `docs/` must come from a file under `outputs/` produced by the
  scripts, with its provenance (synthetic vs production). Never report Production DB performance unless the
  run actually used Production data. Never call `collab_cnn` without the collaborator checkpoint "Model C
  performance".
* **Checkpoints**: load only author-provided, SHA256-verified files (`backbones/checkpoints.py`); keep strict
  state-dict loading; never silently ignore missing or unexpected keys.
* **CUDA**: `run.device: cuda` must fail if CUDA is unavailable, never fall back. Do not claim GPU/DGX
  measurements that were not made on that hardware.
* **DGX host**: no Docker, no root, do not modify drivers/OS/services, never kill other users' GPU processes.
* **Git**: no weights, datasets, archives, caches or outputs in git (`.gitignore`). Work on a feature branch;
  never push to a protected main.
* **Data**: open datasets read-only and in place (mmap); never copy or rewrite Production DB files. The
  directory name of a dataset root is irrelevant (`root` or `root/merged`).
* **Grid adapters**: tokens are physical. Keep each token's original positional row, and do not silently
  apply the 50-sample tokenizer to 0.02° data (that is the G-D0 negative control and must stay labelled so).
* **Scripts**: every script in `scripts/` must start with
  `sys.path[0] = str(Path(__file__).resolve().parents[1] / "src")`. `scripts/profile.py` would otherwise
  shadow the stdlib `profile` module, which torch imports via cProfile (a regression test enforces this).

## Architecture map

* `backbones/encoder.py`: `PretrainedXRDEncoder` (bit-exact upstream; layers `local`, `tokenizer`,
  `block1..12`, `pooled`, `head`, `head_active`; trainability presets).
* `backbones/grid_adapters.py`: `GridAdaptedBackbone.encode(y_raw, layers)`, the single entry point from
  raw native-grid patterns.
* `models/*`: every model takes a batch dict (`ideal`, `perturbed`, optional `cached`, `phys`) and returns
  `{"pred"[, "var"]}` in model space (target × scale). `registry.py` maps YAML names and aliases A–G.
* `training/trainer.py`: `run_training(cfg)`; outputs `config.json`, `history.csv`, `checkpoint_{best,last}.pt`
  (trainable state only), `predictions_val.csv` (physical units), `results.json`.
* `training/feature_cache.py`: valid only for frozen deterministic backbones; the key covers checkpoint,
  adapter, dataset identity, layers and dtype.
* `evaluation/metrics.py`: structure-level (cluster) bootstrap, used for every CI.

## Conventions

* Configs compose through `defaults: [...]`; CLI overrides use dotted keys; `${ENV}` expands, and unresolved
  variables become `null`.
* Physical units in all prediction files and reports. Strain is dimensionless (0.001 = 0.1 %).
* New targets: add a `TargetSpec` in `data/schema.py` (unit, scale, constraint, valid range), and mask
  missing labels rather than imputing them.
* Keep the documentation in `docs/` consistent with the code when behaviour changes.
