#!/usr/bin/env python
"""Evaluate a trained run (best-validation checkpoint) or an externally trained model.

  # re-evaluate a run on validation (default)
  python scripts/evaluate.py --run outputs/smoke/grid_GB_A_frozen
  # confirmatory test evaluation: requires the explicit flag; never used for selection
  python scripts/evaluate.py --run outputs/prod_v1/A_frozen --split test --confirm-test
  # cross-dataset: evaluate a run on another dataset with the same grid (e.g. synthetic -> production)
  python scripts/evaluate.py --run <run> --data-root $SIMXRD_PRODUCTION_V1_ROOT
  # the collaborator's Model C checkpoint (exact architecture, strict load; nothing is retrained)
  python scripts/evaluate.py --config configs/experiments/collab_model_c_eval.yaml \
      model.checkpoint=/path/to/best_model.pt data.root=$SIMXRD_PRODUCTION_V1_ROOT

Evaluation always runs the full forward (no feature cache), writes predictions_<split>[_tag].csv and
eval_<split>[_tag].json into the run directory (or --out for --config mode).
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

# Replace the scripts/ directory on sys.path with src/: scripts/profile.py would otherwise shadow the stdlib
# ``profile`` module (imported lazily by torch via cProfile).
sys.path[0] = str(Path(__file__).resolve().parents[1] / "src")

import torch  # noqa: E402

from simxrd_ml.models.registry import build_model  # noqa: E402
from simxrd_ml.training.trainer import (  # noqa: E402
    _load_trainable,
    build_data,
    physics_features_for_splits,
    predict,
    summarize,
)
from simxrd_ml.utils.config import apply_override, load_config  # noqa: E402
from simxrd_ml.utils.device import resolve_device, resolve_precision  # noqa: E402
from simxrd_ml.utils.io import atomic_write_json, read_json  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--run", help="run directory produced by scripts/train.py")
    g.add_argument("--config", help="evaluate a model built from a config without training (e.g. collaborator CNN)")
    ap.add_argument("--split", default="val", choices=["train", "val", "test"])
    ap.add_argument("--confirm-test", action="store_true", help="required for --split test")
    ap.add_argument("--data-root", default=None)
    ap.add_argument("--checkpoint", default="best", choices=["best", "last"])
    ap.add_argument("--device", default=None)
    ap.add_argument("--precision", default=None)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--tag", default="")
    ap.add_argument("--out", default=None)
    ap.add_argument("overrides", nargs="*")
    args = ap.parse_args()
    if args.split == "test" and not args.confirm_test:
        sys.exit("Refusing to evaluate the test split without --confirm-test (test data must not guide selection).")

    if args.run:
        run = Path(args.run)
        cfg = read_json(run / "config.json")["config"]
        for ov in args.overrides:
            apply_override(cfg, ov)
        out = run
    else:
        cfg = load_config(args.config, args.overrides)
        out = Path(args.out or Path("outputs") / "eval" / cfg.get("run", {}).get("name", Path(args.config).stem))
        out.mkdir(parents=True, exist_ok=True)
    if args.data_root:
        cfg["data"]["root"] = args.data_root
    cfg["data"]["max_samples_per_split"] = None if args.run is None else cfg["data"].get("max_samples_per_split")
    rcfg = cfg.get("run", {})
    device = resolve_device(args.device or rcfg.get("device", "auto"))
    amp = resolve_precision(args.precision or rcfg.get("precision", "fp32"), device)
    data, targets, splits = build_data(cfg)
    model = build_model(cfg["model"], targets, data.grid).to(device)
    phys = None
    if cfg["model"].get("name") in ("physics_hybrid", "F"):
        phys = physics_features_for_splits(data, splits, cfg)
    if args.run:
        ck = torch.load(run / f"checkpoint_{args.checkpoint}.pt", map_location=device, weights_only=False)
        _load_trainable(model, ck["model_trainable"])
    t0 = time.time()
    df = predict(model, splits[args.split], device, args.batch_size, amp, None if phys is None else phys[args.split])
    dt = time.time() - t0
    tag = f"_{args.tag}" if args.tag else ("_xdata" if args.data_root else "")
    df.to_csv(out / f"predictions_{args.split}{tag}.csv", index=False)
    res = summarize(df, targets, args.n_boot)
    res.update({"split": args.split, "dataset": data.info().to_dict(), "checkpoint": args.checkpoint if args.run else
                getattr(model, "checkpoint_meta", None), "inference_samples_per_s": len(df) / max(dt, 1e-9),
                "device": str(device), "autocast": str(amp)})
    atomic_write_json(out / f"eval_{args.split}{tag}.json", res)
    t = targets[0].name
    o = res[t]["overall"]
    ci = res[t].get("bootstrap", {}).get("mae", {})
    print(f"{args.split}: n={o['n']} MAE={o['mae']:.6f} [{ci.get('ci_low', float('nan')):.6f}, "
          f"{ci.get('ci_high', float('nan')):.6f}] RMSE={o['rmse']:.6f} R2={o['r2']:.3f} -> {out}")


if __name__ == "__main__":
    main()
