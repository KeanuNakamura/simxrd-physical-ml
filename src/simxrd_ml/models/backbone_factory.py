"""Build a grid-adapted pretrained (or randomly initialised) backbone from a config dict.

backbone:
  variant: mpfull_aug_bispec        # Zenodo checkpoint identity
  init: pretrained | random         # random = identical architecture, upstream init, no weights
  seed: 0                           # random-init seed
  grid_adapter: {method: G-B, ...}  # see backbones/grid_adapters.py
  trainability: {preset: frozen | pool | last2 | last4 | full, tokenizer: null, pool: null, head: false}
  adapter_trainable: true           # G-D folded weights / G-C missing embedding
  dropout: null                     # override encoder dropout when fine-tuning
  grad_checkpointing: false
"""

from __future__ import annotations

import logging

from simxrd_ml.backbones.checkpoints import DEFAULT_VARIANT, load_bundle
from simxrd_ml.backbones.encoder import ArchitectureSpec, PretrainedXRDEncoder
from simxrd_ml.backbones.grid_adapters import GridAdaptedBackbone, GridAdapterConfig
from simxrd_ml.preprocessing.grid import AngularGrid

log = logging.getLogger(__name__)

# Only used when a *random* backbone is requested and no checkpoint is available (CI/tests). Copied from
# mpfull_aug_bispec/xrd_norm_stats.json (Zenodo 24091709).
FALLBACK_ZSCORE = (0.0204022116959095, 0.07116957008838654)


def build_backbone(cfg: dict, src_grid: AngularGrid) -> GridAdaptedBackbone:
    cfg = dict(cfg or {})
    variant = cfg.get("variant", DEFAULT_VARIANT)
    init = cfg.get("init", "pretrained")
    seed = int(cfg.get("seed", 0))
    bundle = None
    try:
        bundle = load_bundle(variant)
    except FileNotFoundError:
        if init == "pretrained":
            raise
        log.warning("Checkpoint %s not found; random backbone uses default architecture spec", variant)
    if bundle is not None:
        enc = PretrainedXRDEncoder.from_bundle(bundle, init=init, seed=seed)
        zscore = bundle.zscore
    else:
        enc = PretrainedXRDEncoder.random(ArchitectureSpec(), seed=seed)
        zscore = FALLBACK_ZSCORE
    gcfg = GridAdapterConfig(**(cfg.get("grid_adapter") or {}))
    bb = GridAdaptedBackbone(enc, src_grid, gcfg, zscore)
    tr = dict(cfg.get("trainability") or {"preset": "frozen"})
    enc.set_trainability(tr.pop("preset", "frozen"), **tr)
    enc.set_dropout(cfg.get("dropout"))
    enc.grad_checkpointing = bool(cfg.get("grad_checkpointing", False))
    bb.set_adapter_trainable(bool(cfg.get("adapter_trainable", gcfg.method in ("native",) and not enc.frozen)))
    bb.provenance = {
        "variant": variant if bundle is not None else None,
        "init": init,
        "seed": seed,
        "weights_sha256": bundle.weights_sha256 if bundle is not None else None,
        "trainability": enc.trainability,
        "grid_adapter": bb.describe(),
    }
    return bb


def backbone_is_trainable(bb: GridAdaptedBackbone) -> bool:
    return any(p.requires_grad for p in bb.parameters())
