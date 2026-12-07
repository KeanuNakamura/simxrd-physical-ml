#!/usr/bin/env python
"""Independently verify a released checkpoint and write a machine-readable report.

  python scripts/inspect_checkpoint.py                         # default variant
  python scripts/inspect_checkpoint.py --variants all --out outputs/checkpoint_reports

Checks (all derived from the files, nothing assumed):
  * SHA256 of best_val.pt against the pinned value; strict state-dict load (missing/unexpected keys = error)
  * architecture derived from tensor shapes (input bins, window, stride, #windows, depth, widths, head mask)
  * stored vs active parameter counts (gradient reachability in the dense composition-free path),
    inactive modules, fixed (requires_grad=False) tensors, Adam moment coverage, epoch
  * z-score statistics; preprocessing grid
  * bit-level equivalence of the extracted encoder with the unmodified upstream forward (pinned commit)
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

# Replace the scripts/ directory on sys.path with src/: scripts/profile.py would otherwise shadow the stdlib
# ``profile`` module (imported lazily by torch via cProfile).
sys.path[0] = str(Path(__file__).resolve().parents[1] / "src")

import torch  # noqa: E402

from simxrd_ml.backbones import checkpoints as ck  # noqa: E402
from simxrd_ml.backbones.encoder import (  # noqa: E402
    ArchitectureSpec,
    PretrainedXRDEncoder,
    active_parameter_report,
    build_upstream_model,
)
from simxrd_ml.backbones.upstream import UPSTREAM_COMMIT  # noqa: E402
from simxrd_ml.preprocessing.grid import PRETRAINED_GRID  # noqa: E402
from simxrd_ml.utils.io import atomic_write_json, project_root  # noqa: E402


def inspect(variant: str) -> dict:
    b = ck.load_bundle(variant)
    full = ck.load_full_checkpoint(b.weights_path, b.info.best_val_sha256)
    sd = full["model_state_dict"]
    spec = ArchitectureSpec.from_state_dict(sd, b.model_config)
    enc = PretrainedXRDEncoder.from_bundle(b)
    stored = int(sum(v.numel() for v in sd.values() if torch.is_tensor(v) and v.is_floating_point()))
    params = dict(enc.model.named_parameters())
    fresh = build_upstream_model(spec)  # upstream's own requires_grad flags (enc is frozen by default)
    fixed = {n: tuple(p.shape) for n, p in fresh.named_parameters() if not p.requires_grad}
    act = active_parameter_report(enc, ("head",))
    trainable_active = act["n_active"] - sum(params[n].numel() for n in fixed if n not in act["inactive"])

    # Adam moment coverage: how many parameter values carry nonzero optimizer state
    adam = None
    osd = full.get("optimizer_state_dict")
    if isinstance(osd, dict) and "state" in osd:
        n_nonzero = 0
        for st in osd["state"].values():
            if "exp_avg_sq" in st and torch.is_tensor(st["exp_avg_sq"]):
                n_nonzero += int(((st["exp_avg_sq"] != 0) | (st["exp_avg"] != 0)).sum())
        adam = {"n_param_tensors_with_state": len(osd["state"]), "n_values_nonzero_moments": n_nonzero}

    # Equivalence with upstream forward
    torch.manual_seed(0)
    x = torch.randn(4, 1, spec.input_dim)
    with torch.no_grad():
        a = enc.upstream_forward(x)
        f = enc.forward_features(x, ("head",))["head"]
    eq = float((a - f).abs().max())

    return {
        "variant": variant,
        "provenance": b.provenance(),
        "upstream_commit": UPSTREAM_COMMIT,
        "files": {"weights": str(b.weights_path.relative_to(project_root())) if b.weights_path.is_relative_to(project_root())
                  else str(b.weights_path), "sha256_verified": True},
        "epoch": full.get("epoch"),
        "checkpoint_keys": sorted(k for k in full if not k.endswith("state_dict")),
        "architecture": spec.to_dict(),
        "pretrained_grid": PRETRAINED_GRID.to_dict(),
        "zscore": {"mean": b.zscore[0], "std": b.zscore[1]},
        "parameters": {
            "stored_float_values": stored,
            "module_parameters": act["n_total"],
            "active_in_dense_path": act["n_active"],
            "inactive_in_dense_path": act["n_inactive"],
            "inactive_tensors": {k: list(v) for k, v in act["inactive"].items()},
            "fixed_requires_grad_false": {k: list(v) for k, v in fixed.items()},
            "trainable_active": trainable_active,
        },
        "adam_state": adam,
        "upstream_forward_max_abs_diff": eq,
        "upstream_forward_bit_exact": eq == 0.0,
        "head_active_coefficients": None if spec.allowed_indices is None else len(spec.allowed_indices),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--variants", nargs="*", default=[ck.DEFAULT_VARIANT])
    ap.add_argument("--out", default=str(project_root() / "outputs" / "checkpoint_reports"))
    args = ap.parse_args()
    variants = ck.available_variants() if args.variants == ["all"] else args.variants
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for v in variants:
        r = inspect(v)
        atomic_write_json(out / f"{v}.json", r)
        p = r["parameters"]
        print(f"{v:20s} epoch={r['epoch']} stored={p['stored_float_values']:,} active={p['active_in_dense_path']:,} "
              f"trainable_active={p['trainable_active']:,} head_coeffs={r['head_active_coefficients']} "
              f"zscore=({r['zscore']['mean']:.5f},{r['zscore']['std']:.5f}) upstream_exact={r['upstream_forward_bit_exact']}")
        print(f"    inactive: {list(p['inactive_tensors'])[:6]}{' …' if len(p['inactive_tensors']) > 6 else ''}")
        if r["adam_state"]:
            print(f"    adam: {r['adam_state']}")


if __name__ == "__main__":
    main()
