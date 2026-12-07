# DGX Spark setup (native, no Docker, no root)

Target: NVIDIA DGX Spark, GB10 Grace-Blackwell superchip, **aarch64**, CUDA 13 driver stack, unified
CPU/GPU memory.

> **Not verified on hardware.** This repository was developed in a CPU-only x86_64 cloud container with no
> access to the DGX. Every CUDA path is implemented and unit-tested where possible (bf16 autocast,
> explicit-CUDA failure, OOM-safe batch probing), but **no CUDA execution, throughput or memory figure in
> this repository was measured on a DGX Spark**. The first session on the machine should run the commands
> below and record the results in `PROGRESS.md`.

Ground rules (also in `CLAUDE.md`): do not modify drivers, CUDA installs, the OS, firewall or services; do not
kill other users' GPU processes (`doctor.py` lists them read-only); no Docker, no root, no model-serving
stacks.

## 1. Environment

```bash
git clone https://github.com/KeanuNakamura/simxrd-physical-ml.git && cd simxrd-physical-ml
git checkout claude/stoic-planck-mvufpp            # until merged
nvidia-smi                                          # read-only: driver / CUDA version / other processes
bash scripts/setup_env.sh                           # venv (.venv, uv if present) + CUDA torch + package
source .venv/bin/activate
python scripts/doctor.py --require-cuda --gpu-smoke --json outputs/doctor_dgx.json
```

`setup_env.sh` installs torch from `https://download.pytorch.org/whl/cu130` on Linux hosts with
`nvidia-smi`. That index publishes `linux_aarch64` CUDA wheels. If `doctor.py` reports
`cuda available: False`, or a warning that the torch build lacks the GB10 architecture (sm_121), then:

1. check `python -c "import torch; print(torch.__version__, torch.version.cuda, torch.cuda.get_arch_list())"`;
2. try a newer CUDA index, e.g. `TORCH_INDEX_URL=https://download.pytorch.org/whl/cu132 bash scripts/setup_env.sh`,
   or the nightly index (`…/whl/nightly/cu130`);
3. on PyPI-only networks, a plain `pip install torch` on aarch64 may still yield a CUDA build. Verify
   with step 1.

No step requires sudo. Keep the venv on local NVMe (`VENV=/path/to/fast/disk/.venv`).

## 2. Assets

```bash
python scripts/fetch_pretrained.py                  # pinned upstream + mpfull_aug_bispec (1.3 GB archive)
python scripts/fetch_pretrained.py --variants all   # all 8 variants (for G5)
python scripts/inspect_checkpoint.py --variants all # re-verify SHA256, strict load, bit-exact equivalence
```

If the DGX has no internet access, copy `downloads/zenodo_24091709/{main.tar,SHA256SUMS}` and
`third_party/bispectrum-xrd-ml/` from another machine, then run
`python scripts/fetch_pretrained.py --tar downloads/zenodo_24091709/main.tar --skip-upstream`.
Everything after that works offline.

## 3. Data (transferred separately; never copied into the repo)

```bash
export SIMXRD_PRODUCTION_V1_ROOT=/data/SimXRD_dataset_v1     # folder with the 7 files, or parent of merged/
python scripts/validate_dataset.py --root "$SIMXRD_PRODUCTION_V1_ROOT" --profile production_v1
```

This checks shapes, finiteness, split integrity, mapping and label recomputation, and writes the
pretraining-overlap table. For Production DB v2 (`SIMXRD_PRODUCTION_V2_ROOT`), start with `--quick` (no
full-array scan) and run the full scan in the background (`DATA_FORMAT.md` §6).

## 4. First measurements (fill into PROGRESS.md)

```bash
python -m pytest -q -m "cuda or pretrained"          # GPU + checkpoint tests
python scripts/profile.py --device cuda --precision bf16 fp32 \
    --methods G-A G-B G-C G-D G-D:nonoverlap --modes encode train_adapter train_last4 train_full \
    --batch-sizes 32 128 --find-max-batch
```

## 5. Experiments

```bash
# 1) physical baselines + layer-wise analysis (decides the token layer)
python scripts/run_experiments.py --matrix configs/experiments/matrix_production_v1.yaml --group g1
python scripts/analyze_layers.py --data "$SIMXRD_PRODUCTION_V1_ROOT" --out outputs/prod_v1/layerwise \
    --backbones pretrained:G-B random:G-B pretrained:G-A pretrained:G-C:0.5 pretrained:G-D:nonoverlap pretrained:G-D0 \
    --max-pairs 3000 --device cuda
# 2) grid adaptation, then the remaining groups (3 seeds each; resumable, failures do not stop the matrix)
python scripts/run_experiments.py --matrix configs/experiments/matrix_production_v1.yaml --group grid
python scripts/run_experiments.py --matrix configs/experiments/matrix_production_v1.yaml --group g2 g3 g4 g5 g6 g7
python scripts/summarize_results.py --root outputs/prod_v1
# 3) four-grid synthetic study (generated larger on the DGX; the matrix reads data/grid_study/)
python scripts/generate_synthetic_dataset.py --config configs/data/synthetic_grid_study.yaml \
    --out data/grid_study n_per_structure=200 --workers 16
python scripts/run_experiments.py --matrix configs/experiments/matrix_grid_study.yaml
```

Long jobs: run inside `tmux`/`screen` (or `nohup`). `run.stop_after_epochs=N` ends a training invocation
cleanly after N epochs (for wall-time budgets), and `scripts/train.py --resume` or
`run_experiments.py --resume` continues from `checkpoint_last.pt`. Runs that finished are skipped by the
matrix runner.

## 6. Precision, memory and CUDA policy

* `run.device: cuda` is **explicit**. If CUDA is unavailable the run fails instead of falling back to
  CPU.
* `run.precision: bf16` uses autocast for the encoder. Heads, losses and metrics are computed in fp32.
  `doctor.py --gpu-smoke` reports the bf16-vs-fp32 relative difference of pooled features (expected well
  below 5 %). fp16 is available but not the default, because small strain signals are sensitive to
  mantissa precision.
* GB10 memory is unified: host and GPU allocations share one pool. Keep `num_workers` modest (4) and prefer
  the feature cache over very large GPU batches. `profile.py --find-max-batch` catches OOM and empties the
  allocator cache; it never touches other processes.
