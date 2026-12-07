"""Frozen-encoder feature cache: memory-mapped, resumable, provenance-keyed.

Layout (one directory per cache key)::

    <cache_dir>/<key[:16]>/
        manifest.json                      provenance + completeness
        <layer>__ideal.npy                 (n_ideal_rows, ...) indexed by dataset ideal row
        <layer>__perturbed.npy             (n_perturbed_rows, ...) indexed by xrd_row
        done__ideal.npy / done__perturbed.npy   bool masks (rows computed so far)

* Only valid for a **frozen, deterministic** backbone (eval mode, no trainable encoder/adapter parameters).
  The cache refuses to build otherwise: caching trainable or stochastic layers would be mathematically invalid.
* Reference patterns are encoded once per structure (Production DB v1: 1000 instead of 30000).
* The key hashes checkpoint SHA256 (or random-init seed), grid adapter + preprocessing config, dataset identity
  (file sizes + manifest/CSV hashes), layer names, dtype and cache format version. A cache whose manifest
  disagrees with the requested key is rejected.
* Rows are written into pre-allocated ``.npy`` memmaps in chunks; the done-mask is replaced atomically after
  each chunk, so an interrupted run resumes where it stopped.
"""

from __future__ import annotations

import shutil
import time
from pathlib import Path

import numpy as np
import torch

from simxrd_ml.data.paired import PairedXRDData
from simxrd_ml.models.backbone_factory import backbone_is_trainable
from simxrd_ml.utils.io import atomic_save_npy, atomic_write_json, read_json, sha256_file, stable_hash

CACHE_FORMAT = "simxrd-feature-cache/1"


class IncompatibleCacheError(RuntimeError):
    pass


def dataset_identity(data: PairedXRDData) -> dict:
    root = Path(data.root)
    ident = {"root_name": root.name, "provenance": data.provenance, "grid": data.grid.to_dict()}
    for f in ("ideal_xrd.npy", "perturbed_xrd.npy"):
        ident[f] = {"size": (root / f).stat().st_size, "shape": list(np.load(root / f, mmap_mode="r").shape)}
    for f in ("samples.csv", "structures.csv", "merge_manifest.json", "dataset_manifest.json"):
        if (root / f).exists():
            ident[f] = sha256_file(root / f)
    return ident


def cache_key(backbone, data: PairedXRDData, layers: tuple[str, ...], dtype: str) -> dict:
    prov = dict(getattr(backbone, "provenance", {}))
    return {
        "format": CACHE_FORMAT,
        "backbone": {k: prov.get(k) for k in ("variant", "init", "seed", "weights_sha256")},
        "grid_adapter": backbone.describe(),
        "dataset": dataset_identity(data),
        "layers": sorted(layers),
        "dtype": dtype,
    }


class FeatureCache:
    def __init__(self, cache_dir: str | Path, backbone, data: PairedXRDData, layers: tuple[str, ...],
                 dtype: str = "float32", overwrite: bool = False):
        if backbone_is_trainable(backbone):
            raise IncompatibleCacheError("Refusing to cache features of a trainable backbone/adapter")
        self.backbone, self.data, self.layers, self.dtype = backbone, data, tuple(layers), np.dtype(dtype)
        self.key = cache_key(backbone, data, self.layers, dtype)
        self.key_hash = stable_hash(self.key)
        self.dir = Path(cache_dir) / self.key_hash[:16]
        man = self.dir / "manifest.json"
        if man.exists():
            m = read_json(man)
            if m.get("key_hash") != self.key_hash:
                if not overwrite:
                    raise IncompatibleCacheError(f"Cache at {self.dir} has a different key; use overwrite")
                shutil.rmtree(self.dir)
        self.dir.mkdir(parents=True, exist_ok=True)
        if not man.exists():
            atomic_write_json(man, {"key_hash": self.key_hash, "key": self.key, "complete": False,
                                    "created": time.strftime("%Y-%m-%dT%H:%M:%S")})
        self._arrays: dict = {}

    # -------------------------------------------------------------- storage
    def _shape(self, layer: str, n_rows: int) -> tuple[int, ...]:
        T, D = self.backbone.num_tokens, self.backbone.d_model
        if layer in ("pooled",):
            return (n_rows, D)
        if layer == "head_active":
            h = self.backbone.encoder.model.head
            return (n_rows, h.linear.out_features if hasattr(h, "linear") else h.out_features)
        return (n_rows, T, D)

    def _n_rows(self, which: str) -> int:
        return (self.data.ideal if which == "ideal" else self.data.perturbed).shape[0]

    def array(self, layer: str, which: str, mode: str = "r") -> np.ndarray:
        key = (layer, which, mode)
        if key not in self._arrays:
            f = self.dir / f"{layer}__{which}.npy"
            if not f.exists():
                if mode == "r":
                    raise FileNotFoundError(f)
                np.lib.format.open_memmap(f, mode="w+", dtype=self.dtype, shape=self._shape(layer, self._n_rows(which))).flush()
            self._arrays[key] = np.load(f, mmap_mode="r+" if mode != "r" else "r")
        return self._arrays[key]

    def done(self, which: str) -> np.ndarray:
        f = self.dir / f"done__{which}.npy"
        return np.load(f) if f.exists() else np.zeros(self._n_rows(which), dtype=bool)

    def nbytes(self) -> int:
        return sum(f.stat().st_size for f in self.dir.glob("*.npy"))

    # -------------------------------------------------------------- build
    @torch.no_grad()
    def build(self, rows_by_set: dict[str, np.ndarray], device: torch.device, batch_size: int = 64,
              autocast_dtype=None, log_every: int = 20) -> dict:
        self.backbone.eval().to(device)
        stats = {"computed": {}, "seconds": 0.0}
        t0 = time.time()
        for which, rows in rows_by_set.items():
            rows = np.unique(np.asarray(rows, dtype=np.int64))
            done = self.done(which)
            todo = rows[~done[rows]]
            src = self.data.ideal if which == "ideal" else self.data.perturbed
            arrs = {layer: self.array(layer, which, "w") for layer in self.layers}
            for bi, s in enumerate(range(0, len(todo), batch_size)):
                r = todo[s:s + batch_size]
                y = torch.from_numpy(np.asarray(src[r], dtype=np.float32)).to(device)
                with torch.autocast(device.type, dtype=autocast_dtype, enabled=autocast_dtype is not None):
                    f = self.backbone.encode(y, self.layers)
                for layer in self.layers:
                    arrs[layer][r] = f[layer].float().cpu().numpy().astype(self.dtype)
                    arrs[layer].flush()
                done[r] = True
                atomic_save_npy(self.dir / f"done__{which}.npy", done)
                if log_every and bi % log_every == 0:
                    print(f"  cache[{which}] {min(s + batch_size, len(todo))}/{len(todo)}", flush=True)
            stats["computed"][which] = int(len(todo))
        stats["seconds"] = time.time() - t0
        complete = all(self.done(w)[np.unique(r)].all() for w, r in rows_by_set.items())
        m = read_json(self.dir / "manifest.json")
        m.update({"complete_for_requested_rows": bool(complete), "bytes": self.nbytes(),
                  "last_build_seconds": round(stats["seconds"], 2)})
        atomic_write_json(self.dir / "manifest.json", m)
        self._arrays.clear()
        return stats

    def fetch(self, which: str, rows: np.ndarray) -> dict[str, torch.Tensor]:
        rows = np.asarray(rows, dtype=np.int64)
        if not self.done(which)[rows].all():
            raise IncompatibleCacheError(f"Cache incomplete for requested {which} rows")
        uniq, inv = np.unique(rows, return_inverse=True)
        return {layer: torch.from_numpy(np.asarray(self.array(layer, which)[uniq], dtype=np.float32)[inv])
                for layer in self.layers}


class CachedSplit(torch.utils.data.Dataset):
    """Wraps a PairedSplit: batches carry cached features under ``cached`` instead of raw patterns."""

    def __init__(self, ds, cache: FeatureCache, keep_raw: bool = False):
        self.ds, self.cache, self.keep_raw = ds, cache, keep_raw
        self.frame = ds.frame

    def __len__(self):
        return len(self.ds)

    def __getattr__(self, name):  # forward target arrays / frame / rows to the wrapped split
        if name in ("ds", "cache", "keep_raw", "__setstate__"):
            raise AttributeError(name)
        return getattr(self.ds, name)

    def __getitem__(self, idx):
        idx = np.atleast_1d(np.asarray(idx, dtype=np.int64))
        if self.keep_raw:
            b = self.ds[idx.tolist()]
        else:
            b = {
                "target": torch.from_numpy((self.ds.target_values[idx] * self.ds.scales).astype(np.float32)),
                "target_mask": torch.from_numpy(self.ds.target_mask[idx]),
                "xrd_row": torch.from_numpy(self.ds.rows[idx]),
                "structure_index": torch.from_numpy(self.ds.structure_index[idx]),
                "ideal_row": torch.from_numpy(self.ds.ideal_rows[idx]),
                "index": torch.from_numpy(idx),
            }
        b["cached"] = {"ideal": self.cache.fetch("ideal", self.ds.ideal_rows[idx]),
                       "perturbed": self.cache.fetch("perturbed", self.ds.rows[idx])}
        return b
