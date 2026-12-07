#!/usr/bin/env python
"""Layer-wise sensitivity + linear-probe analysis of frozen backbones (pretrained vs random, per grid method).

  python scripts/analyze_layers.py --data data/grid_study/r10-80_s0.02 --out outputs/smoke/layerwise \
      --backbones pretrained:G-B random:G-B pretrained:G-A pretrained:G-C pretrained:G-D0 --max-pairs 400

For every backbone spec ``<init>:<grid method>[:nonoverlap|:<min_coverage>]`` this writes
  <out>/<init>_<method>/sensitivity.csv   per-layer means: rel. L2 change, cosine, zero-/small-strain floor,
                                          Spearman(rel. change, strain_rms), token-change vs peak correlation
  <out>/<init>_<method>/probes.csv        ridge probe per layer (train fit, alpha on val): val MAE/RMSE/R2
  <out>/<init>_<method>/pairs.csv.gz      per-pair statistics
and <out>/summary.csv. Only train/val splits are used.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

# Replace the scripts/ directory on sys.path with src/: scripts/profile.py would otherwise shadow the stdlib
# ``profile`` module (imported lazily by torch via cProfile).
sys.path[0] = str(Path(__file__).resolve().parents[1] / "src")

import pandas as pd  # noqa: E402
import torch  # noqa: E402

from simxrd_ml.evaluation.layerwise import (  # noqa: E402
    DEFAULT_LAYERS,
    layer_statistics,
    linear_probes,
    summarize_sensitivity,
)
from simxrd_ml.models.backbone_factory import build_backbone  # noqa: E402
from simxrd_ml.training.trainer import build_data  # noqa: E402
from simxrd_ml.utils.device import resolve_device  # noqa: E402
from simxrd_ml.utils.io import atomic_write_json  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--variant", default="mpfull_aug_bispec")
    ap.add_argument("--backbones", nargs="+", default=["pretrained:G-B", "random:G-B"])
    ap.add_argument("--layers", nargs="*", default=DEFAULT_LAYERS)
    ap.add_argument("--max-pairs", type=int, default=400, help="pairs per split (train and val)")
    ap.add_argument("--target", default="strain_rms")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    device = resolve_device(args.device)
    cfg = {"data": {"root": args.data, "targets": [args.target]}}
    data, targets, splits = build_data(cfg)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for spec in args.backbones:
        init, method, *opts = spec.split(":")
        gcfg = {"method": method}
        for o in opts:  # e.g. pretrained:G-D:nonoverlap, pretrained:G-C:0.5
            if o == "nonoverlap":
                gcfg["native_stride"] = "nonoverlap"
            else:
                gcfg["min_coverage"] = float(o)
        t0 = time.time()
        bb = build_backbone({"variant": args.variant, "init": init, "seed": args.seed,
                             "grid_adapter": gcfg, "trainability": {"preset": "frozen"}}, data.grid)
        d = out / "_".join([init, method, *opts])
        d.mkdir(exist_ok=True)
        fr_tr, pf_tr = layer_statistics(bb, splits["train"], args.layers, args.batch_size, device, args.max_pairs, args.seed)
        fr_va, pf_va = layer_statistics(bb, splits["val"], args.layers, args.batch_size, device, args.max_pairs, args.seed)
        sens = summarize_sensitivity(fr_va, args.target)
        probes = linear_probes(pf_tr, fr_tr.drop_duplicates("index")[args.target].to_numpy(),
                               pf_va, fr_va.drop_duplicates("index")[args.target].to_numpy())
        merged = sens.merge(probes, on="layer", how="left")
        merged.insert(0, "backbone", f"{init}:{method}")
        merged.to_csv(d / "sensitivity.csv", index=False)
        probes.to_csv(d / "probes.csv", index=False)
        fr_va.to_csv(d / "pairs.csv.gz", index=False)
        atomic_write_json(d / "backbone.json", {"provenance": bb.provenance, "seconds": time.time() - t0})
        rows.append(merged)
        best = probes.loc[probes["val_mae"].idxmin()]
        print(f"{spec:22s} tokens={bb.num_tokens} best probe layer={best['layer']} val MAE={best['val_mae']:.6f} "
              f"R2={best['val_r2']:.3f} ({time.time() - t0:.0f}s)", flush=True)
        del bb
        torch.cuda.empty_cache() if device.type == "cuda" else None
    pd.concat(rows).to_csv(out / "summary.csv", index=False)


if __name__ == "__main__":
    main()
