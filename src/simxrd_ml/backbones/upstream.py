"""Pinned upstream dependency: atomicarchitects/bispectrum-xrd-ml.

We do *not* copy or rewrite the upstream transformer. The upstream repository is checked out at a
pinned commit into ``third_party/bispectrum-xrd-ml`` (git-ignored) and ``training/model.py`` is
imported directly after verifying its SHA256. The upstream module starts with
``from imports import *`` (an upstream helper that pulls in plotly/tqdm/pandas but provides nothing
``model.py`` uses), so we inject an empty ``imports`` shim module while importing.

Upstream code: MIT License, Copyright (c) 2026 Elyssa Hofgard. See third_party/.../LICENSE and
docs/RESEARCH_BACKGROUND.md for attribution and citation.
"""

from __future__ import annotations

import importlib.util
import os
import shutil
import subprocess
import sys
import tarfile
import types
import urllib.request
from pathlib import Path

from simxrd_ml.utils.io import project_root, sha256_file

UPSTREAM_REPO = "atomicarchitects/bispectrum-xrd-ml"
UPSTREAM_URL = f"https://github.com/{UPSTREAM_REPO}.git"
UPSTREAM_COMMIT = "54348893752c14f2a05924ba4bbfd7f26f50a534"
# SHA256 of files we import or rely on, at UPSTREAM_COMMIT.
UPSTREAM_FILE_SHA256 = {
    "training/model.py": "6192da00bb10dd4e2ff68215435548f538bfbfa507f8f78958c9a546f3606032",
    "LICENSE": "6862dc66fd228cd3024cd2f17db3d43e6883201b857e4c6318a5c663a4021f9f",
}
UPSTREAM_LICENSE = "MIT (Copyright (c) 2026 Elyssa Hofgard)"

_MODULE_NAME = "simxrd_ml_upstream_bispectrum_model"


def upstream_dir() -> Path:
    env = os.environ.get("SIMXRD_UPSTREAM_DIR")
    if env:
        return Path(env).expanduser().resolve()
    return project_root() / "third_party" / "bispectrum-xrd-ml"


def verify_upstream(path: Path | None = None) -> dict[str, str]:
    """Verify pinned file hashes. Returns {relpath: sha256}. Raises on mismatch or missing files."""
    root = Path(path) if path else upstream_dir()
    out = {}
    for rel, expected in UPSTREAM_FILE_SHA256.items():
        f = root / rel
        if not f.exists():
            raise FileNotFoundError(
                f"Upstream file {f} not found. Run: python scripts/fetch_pretrained.py --upstream-only"
            )
        got = sha256_file(f)
        if got != expected:
            raise RuntimeError(
                f"Upstream file {rel} SHA256 mismatch: expected {expected}, got {got}. The checkout is "
                f"not at the pinned commit {UPSTREAM_COMMIT} or was modified."
            )
        out[rel] = got
    return out


def fetch_upstream(dest: Path | None = None, force: bool = False) -> Path:
    """Check out the pinned commit. Uses git if available, else the GitHub tarball for the commit."""
    dest = Path(dest) if dest else upstream_dir()
    if dest.exists() and not force:
        try:
            verify_upstream(dest)
            return dest
        except Exception:
            if not force:
                raise
    if dest.exists():
        shutil.rmtree(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    if shutil.which("git"):
        subprocess.run(["git", "clone", "--quiet", UPSTREAM_URL, str(dest)], check=True)
        subprocess.run(["git", "-C", str(dest), "checkout", "--quiet", UPSTREAM_COMMIT], check=True)
    else:  # pragma: no cover - fallback path
        url = f"https://codeload.github.com/{UPSTREAM_REPO}/tar.gz/{UPSTREAM_COMMIT}"
        tmp = dest.parent / f"upstream-{UPSTREAM_COMMIT}.tar.gz"
        urllib.request.urlretrieve(url, tmp)
        with tarfile.open(tmp) as tf:
            tf.extractall(dest.parent, filter="data")
        (dest.parent / f"bispectrum-xrd-ml-{UPSTREAM_COMMIT}").rename(dest)
        tmp.unlink()
    verify_upstream(dest)
    return dest


def load_upstream_model_module(path: Path | None = None) -> types.ModuleType:
    """Import upstream ``training/model.py`` (hash-verified) as an isolated module."""
    if _MODULE_NAME in sys.modules:
        return sys.modules[_MODULE_NAME]
    root = Path(path) if path else upstream_dir()
    verify_upstream(root)
    model_py = root / "training" / "model.py"
    shim_installed = False
    if "imports" not in sys.modules:
        sys.modules["imports"] = types.ModuleType("imports")  # upstream `from imports import *` shim
        shim_installed = True
    try:
        spec = importlib.util.spec_from_file_location(_MODULE_NAME, model_py)
        assert spec is not None and spec.loader is not None
        module = importlib.util.module_from_spec(spec)
        sys.modules[_MODULE_NAME] = module
        spec.loader.exec_module(module)
    finally:
        if shim_installed:
            del sys.modules["imports"]
    return module


def upstream_available() -> bool:
    try:
        verify_upstream()
        return True
    except Exception:
        return False
