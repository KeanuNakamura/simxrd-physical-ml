"""Pretrained checkpoint manager for the Hofgard et al. (2026) released models (Zenodo 24091709).

* Explicit identities: the 8 dense ``main/`` variants below, with their trusted SHA256 (copied from the
  author-provided ``SHA256SUMS`` file, whose own SHA256 is pinned here too).
* Download (``main.tar``, ~1.3 GB) → MD5 check against the Zenodo API value → safe extraction of only the
  requested ``main/<variant>/`` members (no absolute paths, no ``..``, no links) → per-file SHA256 check.
* Offline after setup: everything is read from ``checkpoints/`` (``SIMXRD_CHECKPOINT_DIR`` overrides).
* Only author-provided files whose SHA256 matches the pinned value are ever unpickled. Upstream
  checkpoints contain non-tensor objects, so ``weights_only=True`` is attempted first and full unpickling
  is used only for hash-verified trusted files.
"""

from __future__ import annotations

import hashlib
import os
import tarfile
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import torch
import yaml

from simxrd_ml.utils.io import project_root, read_json, sha256_file

ZENODO_RECORD = "24091709"
ZENODO_DOI = "10.5281/zenodo.24091709"
ZENODO_FILE_URL = "https://zenodo.org/api/records/24091709/files/{name}/content"
MAIN_TAR = {"name": "main.tar", "md5": "2ac463b592185bf85bb9b735e64b5b5d", "size": 1319946240}
SHA256SUMS_SHA256 = "7a61ce49f4577b9555d644011103bad0c740503d65c70a84f23ec0a1e1946e4f"
DEFAULT_VARIANT = "mpfull_aug_bispec"


@dataclass(frozen=True)
class VariantInfo:
    name: str
    pretraining_data: str  # mp20 | mpfull
    augmentation: str  # cag (single Crystalyze Caglioti) | aug (Caglioti sets + strain + texture + bg noise)
    target: str  # bispec | direct
    best_val_sha256: str
    description: str = ""

    @property
    def tar_dir(self) -> str:
        return f"main/{self.name}"


_V = VariantInfo
VARIANTS: dict[str, VariantInfo] = {
    v.name: v
    for v in [
        _V("mp20_cag_bispec", "mp20", "cag", "bispec", "dd4c95437449a8eaaa54579435e1660bc418f1864a6e120bf41c32248ab83afa"),
        _V("mp20_aug_bispec", "mp20", "aug", "bispec", "38ec2f42c7b958bc35eb12a7dbb8e1df875c3e3076272849dbe16a8e73aedd42"),
        _V("mpfull_cag_bispec", "mpfull", "cag", "bispec", "e201a455619df39b3e6f46611e881099fa6837bc0fe9a2798cef78c714f40e9f"),
        _V("mpfull_aug_bispec", "mpfull", "aug", "bispec", "4886024fb1b514798717765fd86b412532ecb602678bd21163a6b3bc001b1ac0"),
        _V("mp20_cag_direct", "mp20", "cag", "direct", "1b3a3935cd8124ca814deee4462ed23becf38b62c9179c0e1271308c7b35af48"),
        _V("mp20_aug_direct", "mp20", "aug", "direct", "aff4f3e1bb90505f68b4c969d1dd86eb89dc44108113a863d2019604dd69999f"),
        _V("mpfull_cag_direct", "mpfull", "cag", "direct", "269214b50727206bcb5f2bc42f53360a956c24a04f2a11d6ec0ffe00913cd4e2"),
        _V("mpfull_aug_direct", "mpfull", "aug", "direct", "18cd00851ddc7e276c817d6a880d0be2f21d95bcbf57bb283969f5d0934dc6b4"),
    ]
}


def checkpoint_root() -> Path:
    env = os.environ.get("SIMXRD_CHECKPOINT_DIR")
    return Path(env).expanduser().resolve() if env else project_root() / "checkpoints" / "zenodo_24091709"


def download_root() -> Path:
    env = os.environ.get("SIMXRD_DOWNLOAD_DIR")
    return Path(env).expanduser().resolve() if env else project_root() / "downloads" / "zenodo_24091709"


def _md5(path: Path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def parse_sha256sums(path: Path) -> dict[str, str]:
    got = sha256_file(path)
    if got != SHA256SUMS_SHA256:
        raise RuntimeError(f"SHA256SUMS hash mismatch ({got}); refusing to trust it")
    out = {}
    for line in Path(path).read_text().splitlines():
        if line.strip():
            digest, name = line.split(maxsplit=1)
            out[name.strip().lstrip("*")] = digest
    return out


def _download(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    req = urllib.request.Request(url, headers={"User-Agent": "simxrd-ml-checkpoint-fetcher"})
    with urllib.request.urlopen(req) as r, open(tmp, "wb") as f:
        while True:
            b = r.read(1 << 22)
            if not b:
                break
            f.write(b)
    os.replace(tmp, dest)


def fetch_archive(dl_dir: Path | None = None, skip_md5: bool = False) -> tuple[Path, Path]:
    """Download (if missing) and verify main.tar and SHA256SUMS. Returns their paths."""
    dl = Path(dl_dir) if dl_dir else download_root()
    sums = dl / "SHA256SUMS"
    if not sums.exists():
        _download(ZENODO_FILE_URL.format(name="SHA256SUMS"), sums)
    parse_sha256sums(sums)
    tar = dl / MAIN_TAR["name"]
    if not tar.exists():
        _download(ZENODO_FILE_URL.format(name=MAIN_TAR["name"]), tar)
    if tar.stat().st_size != MAIN_TAR["size"]:
        raise RuntimeError(f"{tar} has size {tar.stat().st_size}, expected {MAIN_TAR['size']} (incomplete download?)")
    if not skip_md5:
        md5 = _md5(tar)
        if md5 != MAIN_TAR["md5"]:
            raise RuntimeError(f"{tar} md5 {md5} != Zenodo {MAIN_TAR['md5']}")
    return tar, sums


def _safe_members(tf: tarfile.TarFile, prefix: str) -> list[tarfile.TarInfo]:
    out = []
    for m in tf.getmembers():
        name = m.name.lstrip("./")
        if not (name == prefix or name.startswith(prefix + "/")):
            continue
        if m.issym() or m.islnk() or name.startswith("/") or ".." in Path(name).parts:
            raise RuntimeError(f"Unsafe tar member {m.name!r}")
        if m.isfile() or m.isdir():
            out.append(m)
    return out


def extract_variants(variants: list[str], tar_path: Path, sums_path: Path, dest: Path | None = None) -> list[Path]:
    """Extract requested variants from main.tar and verify every extracted file's SHA256."""
    dest = Path(dest) if dest else checkpoint_root()
    sums = parse_sha256sums(sums_path)
    out = []
    with tarfile.open(tar_path) as tf:
        for name in variants:
            info = VARIANTS[name]
            members = _safe_members(tf, info.tar_dir)
            if not members:
                raise RuntimeError(f"Variant {name} not found in {tar_path}")
            tf.extractall(dest, members=members, filter="data")
            vdir = dest / info.tar_dir
            verify_variant_dir(vdir, sums, info)
            out.append(vdir)
    (dest / "SHA256SUMS").write_bytes(Path(sums_path).read_bytes())
    return out


def verify_variant_dir(vdir: Path, sums: dict[str, str], info: VariantInfo) -> dict[str, str]:
    checked = {}
    for rel, digest in sums.items():
        if rel.startswith(info.tar_dir + "/"):
            f = vdir.parent.parent / rel
            if not f.exists():
                raise FileNotFoundError(f"Missing {f}")
            got = sha256_file(f)
            if got != digest:
                raise RuntimeError(f"SHA256 mismatch for {rel}: {got} != {digest}")
            checked[rel] = got
    if sums.get(f"{info.tar_dir}/best_val.pt") != info.best_val_sha256:
        raise RuntimeError(f"SHA256SUMS entry for {info.name} differs from the pinned value")
    return checked


@dataclass
class CheckpointBundle:
    """Everything needed to rebuild one pretrained encoder, read from an extracted variant directory."""

    info: VariantInfo
    directory: Path
    model_config: dict
    data_config: dict
    train_config: dict
    xrd_norm_stats: dict
    lat_norm_stats: dict | None
    weights_path: Path
    weights_sha256: str
    extra: dict = field(default_factory=dict)

    @property
    def name(self) -> str:
        return self.info.name

    @property
    def zscore(self) -> tuple[float, float]:
        return float(self.xrd_norm_stats["xrd_mean"]), float(self.xrd_norm_stats["xrd_std"])

    def load_state_dict(self) -> dict[str, torch.Tensor]:
        return load_trusted_state_dict(self.weights_path, self.info.best_val_sha256)

    def provenance(self) -> dict[str, Any]:
        return {
            "variant": self.info.name,
            "zenodo_doi": ZENODO_DOI,
            "weights_sha256": self.weights_sha256,
            "pretraining_data": self.info.pretraining_data,
            "augmentation": self.info.augmentation,
            "target": self.info.target,
        }


_TRUSTED_CACHE: dict[str, dict] = {}


def load_trusted_state_dict(path: Path, expected_sha256: str) -> dict[str, torch.Tensor]:
    digest = sha256_file(path)
    if digest != expected_sha256:
        raise RuntimeError(f"Refusing to load {path}: SHA256 {digest} != trusted {expected_sha256}")
    if digest in _TRUSTED_CACHE:
        return _TRUSTED_CACHE[digest]["model_state_dict"]
    try:
        ckpt = torch.load(path, map_location="cpu", weights_only=True)
    except Exception:
        # Author-provided file, hash-verified above: full unpickling is acceptable here only.
        ckpt = torch.load(path, map_location="cpu", weights_only=False)
    if not isinstance(ckpt, dict) or "model_state_dict" not in ckpt:
        raise RuntimeError(f"{path} does not contain 'model_state_dict'")
    _TRUSTED_CACHE[digest] = ckpt
    return ckpt["model_state_dict"]


def load_full_checkpoint(path: Path, expected_sha256: str) -> dict:
    load_trusted_state_dict(path, expected_sha256)
    return _TRUSTED_CACHE[expected_sha256]


def _yaml(p: Path) -> dict:
    return yaml.safe_load(p.read_text()) if p.exists() else {}


def load_bundle(variant: str = DEFAULT_VARIANT, root: Path | None = None, verify: bool = True) -> CheckpointBundle:
    if variant not in VARIANTS:
        raise KeyError(f"Unknown variant '{variant}'. Known: {sorted(VARIANTS)}")
    info = VARIANTS[variant]
    root = Path(root) if root else checkpoint_root()
    vdir = root / info.tar_dir
    weights = vdir / "best_val.pt"
    if not weights.exists():
        raise FileNotFoundError(
            f"Pretrained weights for '{variant}' not found at {weights}.\n"
            f"Fetch them with: python scripts/fetch_pretrained.py --variants {variant}\n"
            "(or set SIMXRD_CHECKPOINT_DIR to an existing extracted 'main/..' parent directory)."
        )
    digest = info.best_val_sha256
    if verify:
        digest = sha256_file(weights)
        if digest != info.best_val_sha256:
            raise RuntimeError(f"{weights}: SHA256 {digest} != pinned {info.best_val_sha256}")
    norm = vdir / "xrd_norm_stats.json"
    if not norm.exists():
        raise FileNotFoundError(f"{norm} missing; dense checkpoints require xrd_norm_stats.json")
    lat = vdir / "lat_norm_stats.json"
    return CheckpointBundle(
        info=info,
        directory=vdir,
        model_config=_yaml(vdir / "model_config.yaml"),
        data_config=_yaml(vdir / "data_config.yaml"),
        train_config=_yaml(vdir / "train_config.yaml"),
        xrd_norm_stats=read_json(norm),
        lat_norm_stats=read_json(lat) if lat.exists() else None,
        weights_path=weights,
        weights_sha256=digest,
    )


def available_variants(root: Path | None = None) -> list[str]:
    root = Path(root) if root else checkpoint_root()
    return [n for n, i in VARIANTS.items() if (root / i.tar_dir / "best_val.pt").exists()]
