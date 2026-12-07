#!/usr/bin/env python
"""Fetch the pinned upstream source and the author-released checkpoints (Zenodo 24091709).

  python scripts/fetch_pretrained.py                          # upstream + default variant (mpfull_aug_bispec)
  python scripts/fetch_pretrained.py --variants all           # all 8 dense variants
  python scripts/fetch_pretrained.py --upstream-only
  python scripts/fetch_pretrained.py --tar /path/to/main.tar  # use an already downloaded archive (offline copy)

Integrity: main.tar MD5 against the Zenodo value, SHA256SUMS against the pinned SHA256, every extracted file
against SHA256SUMS. Only the requested ``main/<variant>/`` members are extracted (safe paths only). The ~1.3 GB
archive is kept in downloads/ (gitignored) unless --delete-archive.
Environment overrides: SIMXRD_UPSTREAM_DIR, SIMXRD_CHECKPOINT_DIR.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

# Replace the scripts/ directory on sys.path with src/: scripts/profile.py would otherwise shadow the stdlib
# ``profile`` module (imported lazily by torch via cProfile).
sys.path[0] = str(Path(__file__).resolve().parents[1] / "src")

from simxrd_ml.backbones import checkpoints as ck  # noqa: E402
from simxrd_ml.backbones import upstream as up  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--variants", nargs="*", default=[ck.DEFAULT_VARIANT], help="variant names or 'all'")
    ap.add_argument("--upstream-only", action="store_true")
    ap.add_argument("--skip-upstream", action="store_true")
    ap.add_argument("--tar", default=None, help="existing main.tar (SHA256SUMS must sit next to it or be downloadable)")
    ap.add_argument("--skip-md5", action="store_true", help="skip the 1.3 GB MD5 pass (per-file SHA256 still checked)")
    ap.add_argument("--delete-archive", action="store_true")
    args = ap.parse_args()

    if not args.skip_upstream:
        path = up.fetch_upstream()
        print(f"upstream: {path} @ {up.UPSTREAM_COMMIT[:12]} verified {up.verify_upstream(path)}")
    if args.upstream_only:
        return
    variants = list(ck.VARIANTS) if args.variants == ["all"] else args.variants
    for v in variants:
        if v not in ck.VARIANTS:
            sys.exit(f"Unknown variant {v}; options: {list(ck.VARIANTS)}")
    missing = [v for v in variants if v not in ck.available_variants()]
    if missing:
        if args.tar:
            tar = Path(args.tar)
            sums = tar.parent / "SHA256SUMS"
            if not sums.exists():
                ck._download(ck.ZENODO_FILE_URL.format(name="SHA256SUMS"), sums)
            ck.parse_sha256sums(sums)  # verifies the pinned SHA256 of SHA256SUMS
            if tar.stat().st_size != ck.MAIN_TAR["size"]:
                sys.exit(f"{tar}: size {tar.stat().st_size} != {ck.MAIN_TAR['size']}")
            if not args.skip_md5 and ck._md5(tar) != ck.MAIN_TAR["md5"]:
                sys.exit(f"{tar}: MD5 mismatch with Zenodo")
        else:
            tar, sums = ck.fetch_archive(skip_md5=args.skip_md5)
        ck.extract_variants(missing, tar, sums)
        if args.delete_archive and not args.tar:
            tar.unlink()
    for v in variants:
        b = ck.load_bundle(v)
        print(f"{v:20s} OK  sha256={b.weights_sha256[:16]}…  zscore=({b.zscore[0]:.6f}, {b.zscore[1]:.6f})  dir={b.directory}")


if __name__ == "__main__":
    main()
