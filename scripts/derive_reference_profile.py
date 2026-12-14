#!/usr/bin/env python
"""Derive a dataset view whose *ideal* (reference) channel is re-rendered with a peak profile.

Production DB v1 stores the ideal pattern as pymatgen sticks on the nearest 0.02° bin (delta peaks, max 100).
The pretrained bispectrum transformer only ever saw Gaussian-broadened patterns (Caglioti U, V, W = 0.05, −0.06,
0.07). This script treats every nonzero bin of the ideal channel as a stick at the bin centre and renders it with
the pretraining profile (or a fixed-FWHM Gaussian), then rescales to max 100. It is a deterministic function of
the provided ideal channel only (no labels, no structures).

The output directory contains the new ``ideal_xrd.npy`` (S × 3500, small) and **symlinks** to every other file of
the source dataset; nothing of the source is copied or modified. ``dataset_manifest.json`` records the derivation.

  python scripts/derive_reference_profile.py --src data/surrogate_v1_wpem --out data/surrogate_v1_wpem_refcag
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path[0] = str(Path(__file__).resolve().parents[1] / "src")

import numpy as np  # noqa: E402

from simxrd_ml.data.paired import resolve_dataset_root  # noqa: E402
from simxrd_ml.utils.io import atomic_write_json, sha256_file  # noqa: E402


def caglioti_fwhm(tt_deg: np.ndarray, U=0.05, V=-0.06, W=0.07) -> np.ndarray:
    t = np.tan(np.radians(tt_deg / 2))
    return np.sqrt(np.maximum(U * t**2 + V * t + W, 1e-8))


def render(ideal: np.ndarray, tt: np.ndarray, fwhm_fn, cutoff: float = 5.0) -> np.ndarray:
    out = np.zeros_like(ideal, dtype=np.float64)
    step = tt[1] - tt[0]
    for s in range(ideal.shape[0]):
        idx = np.nonzero(ideal[s] > 0)[0]
        if idx.size == 0:
            continue
        mu, w = tt[idx], ideal[s, idx]
        sig = fwhm_fn(mu) / (2 * np.sqrt(2 * np.log(2)))
        half = int(np.ceil(cutoff * sig.max() / step))
        y = np.zeros(len(tt))
        for m, a, sg, i in zip(mu, w, sig, idx):
            lo, hi = max(0, i - half), min(len(tt), i + half + 1)
            y[lo:hi] += a * np.exp(-0.5 * ((tt[lo:hi] - m) / sg) ** 2)  # height-preserving (pymatgen-like)
        out[s] = y * (100.0 / y.max())
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--profile", default="caglioti", help="'caglioti' (pretraining U,V,W) or a fixed FWHM in degrees")
    args = ap.parse_args()
    src = resolve_dataset_root(args.src)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    man_src = json.loads((src / "dataset_manifest.json").read_text()) if (src / "dataset_manifest.json").exists() else {}
    grid = man_src.get("grid", {"start": 10.0, "step": 0.02, "n": 3500})
    tt = grid["start"] + grid["step"] * np.arange(grid["n"])
    ideal = np.load(src / "ideal_xrd.npy", mmap_mode="r")
    fn = caglioti_fwhm if args.profile == "caglioti" else (lambda m, f=float(args.profile): np.full_like(m, f))
    new = render(np.asarray(ideal, dtype=np.float64), tt, fn)
    np.save(out / "ideal_xrd.npy", new.astype(ideal.dtype))
    for f in src.iterdir():
        if f.name in ("ideal_xrd.npy", "dataset_manifest.json", "chunks") or (out / f.name).exists():
            continue
        (out / f.name).symlink_to(f.resolve())
    man = dict(man_src)
    man.update({"name": f"{man_src.get('name', src.name)}__ref_{args.profile}",
                "derived_from": {"path": str(src.resolve()), "ideal_sha256": sha256_file(src / "ideal_xrd.npy")},
                "ideal_rerendered": {"profile": args.profile,
                                     "caglioti_UVW": [0.05, -0.06, 0.07] if args.profile == "caglioti" else None,
                                     "note": "nonzero ideal bins rendered as height-preserving Gaussians, max 100"}})
    atomic_write_json(out / "dataset_manifest.json", man)
    print(f"wrote {out}: ideal {new.shape}, profile {args.profile}")


if __name__ == "__main__":
    main()
