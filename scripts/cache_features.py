#!/usr/bin/env python
"""Precompute the frozen-backbone feature cache for a training config (all splits, or chosen ones).

  python scripts/cache_features.py --config configs/experiments/smoke_cpu.yaml
  python scripts/cache_features.py --config configs/experiments/prod_v1_frozen_A.yaml --layers pooled block12 \
      run.device=cuda run.precision=bf16 training.feature_cache.batch_size=256

The cache key covers checkpoint SHA256 / random seed, grid adapter, dataset identity, layers and dtype, so a cache
built here is reused automatically by scripts/train.py with the same settings. Building is resumable (done-masks).
Reference patterns are encoded once per structure. Storage estimate is printed before building.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

# Replace the scripts/ directory on sys.path with src/: scripts/profile.py would otherwise shadow the stdlib
# ``profile`` module (imported lazily by torch via cProfile).
sys.path[0] = str(Path(__file__).resolve().parents[1] / "src")

import numpy as np  # noqa: E402

from simxrd_ml.models.registry import build_model  # noqa: E402
from simxrd_ml.training.feature_cache import FeatureCache  # noqa: E402
from simxrd_ml.training.trainer import build_data  # noqa: E402
from simxrd_ml.utils.config import load_config  # noqa: E402
from simxrd_ml.utils.device import resolve_device, resolve_precision  # noqa: E402
from simxrd_ml.utils.io import project_root  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--layers", nargs="*", default=None, help="default: the model's feature_layers")
    ap.add_argument("--splits", nargs="*", default=["train", "val", "test"])
    ap.add_argument("--estimate-only", action="store_true")
    ap.add_argument("overrides", nargs="*")
    args = ap.parse_args()
    cfg = load_config(args.config, args.overrides)
    rcfg, fc = cfg.get("run", {}), (cfg.get("training", {}).get("feature_cache") or {})
    device = resolve_device(rcfg.get("device", "auto"))
    amp = resolve_precision(rcfg.get("precision", "fp32"), device)
    data, targets, splits = build_data(cfg)
    model = build_model(cfg["model"], targets, data.grid)
    if not hasattr(model, "backbone"):
        sys.exit(f"model {cfg['model']['name']} has no pretrained backbone; nothing to cache")
    layers = tuple(args.layers or model.feature_layers)
    cache = FeatureCache(fc.get("dir") or project_root() / "cache" / "features", model.backbone, data, layers,
                         fc.get("dtype", "float32"))
    rows = {"ideal": np.concatenate([splits[s].ideal_rows for s in args.splits]),
            "perturbed": np.concatenate([splits[s].rows for s in args.splits])}
    n_i, n_p = len(np.unique(rows["ideal"])), len(np.unique(rows["perturbed"]))
    per = sum(int(np.prod(cache._shape(lay, 1)[1:])) for lay in layers) * np.dtype(fc.get("dtype", "float32")).itemsize
    full = per * (data.ideal.shape[0] + data.perturbed.shape[0])
    print(f"cache dir {cache.dir}\n layers {layers} tokens={model.backbone.num_tokens} "
          f"bytes/pattern={per:,} requested patterns={n_i + n_p:,} files (all rows allocated) ≈ {full / 1e9:.2f} GB")
    if args.estimate_only:
        return
    stats = cache.build(rows, device, int(fc.get("batch_size", 64)), amp)
    print(f"built: {stats}  size on disk {cache.nbytes() / 1e9:.2f} GB")


if __name__ == "__main__":
    main()
