#!/usr/bin/env python
"""Train (and evaluate) one configuration.

  python scripts/train.py --config configs/experiments/smoke_cpu.yaml
  python scripts/train.py --config configs/experiments/smoke_cpu.yaml model.name=D2 run.name=smoke_d2
  python scripts/train.py --config <cfg> --resume            # continue an interrupted run (same run.name)
  python scripts/train.py --config <cfg> run.evaluate_test=true   # only for confirmatory runs
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

# Replace the scripts/ directory on sys.path with src/: scripts/profile.py would otherwise shadow the stdlib
# ``profile`` module (imported lazily by torch via cProfile).
sys.path[0] = str(Path(__file__).resolve().parents[1] / "src")

from simxrd_ml.training.trainer import run_training  # noqa: E402
from simxrd_ml.utils.config import load_config  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("overrides", nargs="*", help="dotted key=value overrides")
    args = ap.parse_args()
    cfg = load_config(args.config, args.overrides)
    run_dir = run_training(cfg, resume=args.resume)
    print(f"Run directory: {run_dir}")


if __name__ == "__main__":
    main()
