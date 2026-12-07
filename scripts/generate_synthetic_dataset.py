#!/usr/bin/env python
"""Generate a synthetic paired-XRD dataset (Production DB v1 schema) on one or more angular grids.

Examples:
  python scripts/generate_synthetic_dataset.py --config configs/data/synthetic_fixture.yaml --out data/fixture
  python scripts/generate_synthetic_dataset.py --config configs/data/synthetic_dev.yaml --out data/synthetic_dev --workers 4
  python scripts/generate_synthetic_dataset.py --config configs/data/synthetic_grid_study.yaml --out data/grid_study
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

# Replace the scripts/ directory on sys.path with src/: scripts/profile.py would otherwise shadow the stdlib
# ``profile`` module (imported lazily by torch via cProfile).
sys.path[0] = str(Path(__file__).resolve().parents[1] / "src")

from simxrd_ml.data.synthetic import SyntheticConfig, generate  # noqa: E402
from simxrd_ml.data.validation import validate_dataset  # noqa: E402
from simxrd_ml.utils.config import load_config  # noqa: E402
from simxrd_ml.utils.io import atomic_write_json  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--out", required=True, help="output root; one sub-directory per grid")
    ap.add_argument("--workers", type=int, default=None)
    ap.add_argument("--no-validate", action="store_true")
    ap.add_argument("overrides", nargs="*", help="key=value overrides of the synthetic section")
    args = ap.parse_args()
    cfg_dict = load_config(args.config, [f"synthetic.{o}" for o in args.overrides])["synthetic"]
    if args.workers is not None:
        cfg_dict["workers"] = args.workers
    cfg = SyntheticConfig(**cfg_dict)
    out = generate(cfg, args.out)
    for name, d in out.items():
        print(f"[{name}] -> {d}")
        if not args.no_validate:
            rep = validate_dataset(d, hash_files=False)
            atomic_write_json(Path(d) / "validation_report.json", rep)
            bad = [k for k, c in rep["checks"].items() if not c["ok"]]
            print(f"  validation ok={rep['ok']} failed={bad} counts={json.dumps(rep['counts']['samples_per_split'])}")
            if not rep["ok"]:
                sys.exit(1)


if __name__ == "__main__":
    main()
