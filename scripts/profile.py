#!/usr/bin/env python
"""Throughput / memory profiling of grid-adapted backbones (forward-only and training steps).

  python scripts/profile.py --device cpu --methods G-A G-B G-D --batch-sizes 8 32 --iters 3
  python scripts/profile.py --device cuda --precision bf16 fp32 --methods G-A G-B G-C G-D G-D:nonoverlap \
      --modes encode train_frozen_head train_last4 train_full --find-max-batch
  python scripts/profile.py --device cuda --grid 10:0.02:3500 --grid 5:0.01:8500 ...

Measures, per (grid method, mode, precision, batch size): patterns/s (pairs/s = half), ms/batch, peak memory
(CUDA allocator high-water mark; process RSS on CPU), token count and trainable parameters. ``--find-max-batch``
doubles the batch until CUDA OOM (caught, cache emptied) and reports the largest that fit. Synthetic inputs
only: numbers are throughput characteristics, not accuracy. Timing excludes the first (warm-up) iterations.
Shorter token sequences do not automatically mean higher throughput: measure, do not assume.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

# This file is named like the stdlib ``profile`` module: replace the script directory on sys.path so that
# ``import profile`` (used e.g. by cProfile) still resolves to the standard library.
sys.path[0] = str(Path(__file__).resolve().parents[1] / "src")

import pandas as pd  # noqa: E402
import torch  # noqa: E402

from simxrd_ml.models.backbone_factory import build_backbone  # noqa: E402
from simxrd_ml.preprocessing.grid import PRODUCTION_V1_GRID, AngularGrid  # noqa: E402
from simxrd_ml.training.trainer import peak_memory_mb  # noqa: E402
from simxrd_ml.utils.device import device_report, resolve_device, resolve_precision  # noqa: E402
from simxrd_ml.utils.io import atomic_write_json, project_root  # noqa: E402

MODES = {
    "encode": {"preset": "frozen", "grad": False},
    "train_frozen_head": {"preset": "frozen", "grad": False, "head": True},
    "train_adapter": {"preset": "frozen", "grad": True, "adapter": True},
    "train_last4": {"preset": "last4", "grad": True},
    "train_full": {"preset": "full", "grad": True},
}


def parse_method(s: str) -> dict:
    m, *opt = s.split(":")
    g = {"method": m}
    if opt and opt[0] == "nonoverlap":
        g["native_stride"] = "nonoverlap"
    return g


def run_one(bb, mode: str, B: int, n_src: int, device, amp, iters: int, warmup: int) -> dict:
    spec = MODES[mode]
    head = torch.nn.Linear(bb.d_model, 1).to(device)
    params = [p for p in bb.parameters() if p.requires_grad] + list(head.parameters())
    opt = torch.optim.AdamW(params, lr=1e-5) if spec["grad"] or spec.get("head") else None
    y = torch.rand(B, n_src, device=device) * 100
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    times = []
    for it in range(warmup + iters):
        if device.type == "cuda":
            torch.cuda.synchronize()
        t = time.perf_counter()
        with torch.autocast(device.type, dtype=amp, enabled=amp is not None):
            if spec["grad"]:
                f = bb.encode(y, ("pooled",))["pooled"]
            else:
                with torch.no_grad():
                    f = bb.encode(y, ("pooled",))["pooled"]
            if opt is not None:
                loss = head(f.float()).pow(2).mean()
        if opt is not None:
            loss.backward()
            opt.step()
            opt.zero_grad(set_to_none=True)
        if device.type == "cuda":
            torch.cuda.synchronize()
        if it >= warmup:
            times.append(time.perf_counter() - t)
    ms = 1e3 * sum(times) / len(times)
    return {"ms_per_batch": ms, "patterns_per_s": B / (ms / 1e3), "peak_memory_mb": peak_memory_mb(device),
            "trainable_backbone_params": sum(p.numel() for p in bb.parameters() if p.requires_grad)}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--precision", nargs="+", default=["fp32"])
    ap.add_argument("--methods", nargs="+", default=["G-A", "G-B", "G-C", "G-D", "G-D:nonoverlap"])
    ap.add_argument("--modes", nargs="+", default=["encode"], choices=list(MODES))
    ap.add_argument("--batch-sizes", nargs="+", type=int, default=[16, 64])
    ap.add_argument("--grid", action="append", default=None, help="start:step:n of the source grid (repeatable)")
    ap.add_argument("--iters", type=int, default=5)
    ap.add_argument("--warmup", type=int, default=2)
    ap.add_argument("--find-max-batch", action="store_true")
    ap.add_argument("--max-batch-limit", type=int, default=4096)
    ap.add_argument("--variant", default="mpfull_aug_bispec")
    ap.add_argument("--out", default=str(project_root() / "outputs" / "profile"))
    args = ap.parse_args()

    device = resolve_device(args.device)
    grids = [AngularGrid(float(a), float(b), int(c)) for a, b, c in (g.split(":") for g in args.grid)] \
        if args.grid else [PRODUCTION_V1_GRID]
    rows = []
    for grid in grids:
        for ms in args.methods:
            for mode in args.modes:
                spec = MODES[mode]
                gcfg = parse_method(ms)
                try:
                    bb = build_backbone({"variant": args.variant, "grid_adapter": gcfg,
                                         "trainability": {"preset": spec["preset"]},
                                         "adapter_trainable": spec.get("adapter", spec["preset"] != "frozen") and
                                         gcfg["method"] in ("G-D", "native")}, grid).to(device)
                except ValueError as e:
                    print(f"skip {ms} on {grid}: {e}")
                    continue
                if spec["grad"] and not any(p.requires_grad for p in bb.parameters()):
                    print(f"skip {ms}/{mode}: nothing trainable")
                    continue
                bb.train(spec["grad"]) if spec["preset"] != "frozen" else bb.eval()
                for prec in args.precision:
                    amp = resolve_precision(prec, device)
                    sizes = list(args.batch_sizes)
                    if args.find_max_batch and device.type == "cuda":
                        b, best = sizes[0], None
                        while b <= args.max_batch_limit:
                            try:
                                run_one(bb, mode, b, grid.n, device, amp, 1, 1)
                                best = b
                                b *= 2
                            except torch.OutOfMemoryError:
                                break
                            finally:
                                torch.cuda.empty_cache()
                        print(f"  max batch {ms}/{mode}/{prec}: {best}")
                        if best and best not in sizes:
                            sizes.append(best)
                    for B in sizes:
                        try:
                            r = run_one(bb, mode, B, grid.n, device, amp, args.iters, args.warmup)
                        except torch.OutOfMemoryError:
                            torch.cuda.empty_cache()
                            r = {"oom": True}
                        rec = {"grid": f"{grid.start}:{grid.step}:{grid.n}", "method": ms, "mode": mode,
                               "precision": prec, "batch": B, "tokens": bb.num_tokens,
                               "adapter_params": bb.describe()["adapter_params"], **r}
                        rows.append(rec)
                        print({k: (round(v, 2) if isinstance(v, float) else v) for k, v in rec.items()}, flush=True)
                del bb
                if device.type == "cuda":
                    torch.cuda.empty_cache()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    tag = f"{device.type}_{time.strftime('%Y%m%d_%H%M%S')}"
    pd.DataFrame(rows).to_csv(out / f"profile_{tag}.csv", index=False)
    atomic_write_json(out / f"profile_{tag}.json", {"device": device_report().to_dict(), "rows": rows,
                                                    "note": "synthetic inputs; throughput only"})
    print(f"wrote {out}/profile_{tag}.csv")


if __name__ == "__main__":
    main()
