"""YAML configuration loading with `defaults` composition and dotted CLI overrides.

A config file may contain a top-level ``defaults: [path, ...]`` list of other YAML files (paths
relative to the config file or to the repository ``configs/`` directory) that are deep-merged first.
Overrides use ``key.sub=value`` syntax and values are parsed as YAML scalars.
"""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import yaml

from simxrd_ml.utils.io import project_root


def deep_merge(base: dict, other: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in other.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = deep_merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def _resolve(ref: str, rel_to: Path) -> Path:
    for cand in (rel_to / ref, project_root() / "configs" / ref, project_root() / ref, Path(ref)):
        if cand.exists():
            return cand
    raise FileNotFoundError(f"Config '{ref}' not found relative to {rel_to} or configs/")


def load_config(path: str | Path, overrides: list[str] | None = None) -> dict:
    path = Path(path)
    if not path.exists():
        path = _resolve(str(path), Path.cwd())
    with open(path) as f:
        cfg = yaml.safe_load(f) or {}
    defaults = cfg.pop("defaults", []) or []
    merged: dict = {}
    for ref in defaults:
        merged = deep_merge(merged, load_config(_resolve(ref, path.parent)))
    merged = deep_merge(merged, cfg)
    for ov in overrides or []:
        apply_override(merged, ov)
    return merged


def apply_override(cfg: dict, override: str) -> None:
    if "=" not in override:
        raise ValueError(f"Override must look like key.sub=value, got '{override}'")
    key, raw = override.split("=", 1)
    value = yaml.safe_load(raw) if raw != "" else None
    node = cfg
    parts = key.strip().split(".")
    for p in parts[:-1]:
        if p not in node or not isinstance(node[p], dict):
            node[p] = {}
        node = node[p]
    node[parts[-1]] = value


def get(cfg: dict, dotted: str, default: Any = None) -> Any:
    node: Any = cfg
    for p in dotted.split("."):
        if not isinstance(node, dict) or p not in node:
            return default
        node = node[p]
    return node
