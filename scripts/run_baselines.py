#!/usr/bin/env python
"""Physical (non-neural) baselines on a paired dataset.

  python scripts/run_baselines.py --data data/grid_study/r10-80_s0.02 --out outputs/smoke/baselines
  python scripts/run_baselines.py --data $SIMXRD_PRODUCTION_V1_ROOT --out outputs/prod_v1/baselines --test

Fitted baselines are fit on train, alpha chosen on validation. ``--test`` additionally scores the test split
(confirmatory runs only). Feature extraction is cached under cache/features (keyed by dataset identity).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

# Replace the scripts/ directory on sys.path with src/: scripts/profile.py would otherwise shadow the stdlib
# ``profile`` module (imported lazily by torch via cProfile).
sys.path[0] = str(Path(__file__).resolve().parents[1] / "src")

from simxrd_ml.evaluation.baselines import run_physics_baselines  # noqa: E402
from simxrd_ml.evaluation.metrics import evaluate_predictions  # noqa: E402
from simxrd_ml.training.trainer import build_data, physics_features_for_splits  # noqa: E402
from simxrd_ml.utils.io import atomic_write_json  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--targets", nargs="*", default=["strain_rms"])
    ap.add_argument("--test", action="store_true", help="also score the test split")
    ap.add_argument("--max-samples-per-split", type=int, default=None)
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--cache-dir", default=None)
    args = ap.parse_args()

    cfg = {"data": {"root": args.data, "targets": args.targets, "max_samples_per_split": args.max_samples_per_split},
           "training": {"feature_cache": {"dir": args.cache_dir}}}
    data, targets, splits = build_data(cfg)
    feats = physics_features_for_splits(data, splits, cfg)
    eval_splits = ("val", "test") if args.test else ("val",)
    preds = run_physics_baselines(splits, feats, targets, eval_splits)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    summary = {}
    for name, by_split in preds.items():
        summary[name] = {}
        d = out / name
        d.mkdir(exist_ok=True)
        for sp, df in by_split.items():
            df.to_csv(d / f"predictions_{sp}.csv", index=False)
            summary[name][sp] = {t.name: evaluate_predictions(df, t.name, n_boot=args.n_boot)
                                 for t in targets if df[f"{t.name}_pred"].notna().any()}
        if "alpha" in next(iter(by_split.values())).attrs:
            summary[name]["alpha"] = next(iter(by_split.values())).attrs["alpha"]
        atomic_write_json(d / "results.json", summary[name])
        row = summary[name]["val"].get(targets[0].name, {}).get("overall", {})
        print(f"{name:28s} val MAE {row.get('mae', float('nan')):.6f}  RMSE {row.get('rmse', float('nan')):.6f}  "
              f"R2 {row.get('r2', float('nan')):.3f}")
    atomic_write_json(out / "summary.json", {"dataset": data.info().to_dict(), "test_evaluated": args.test,
                                             "baselines": summary})


if __name__ == "__main__":
    main()
