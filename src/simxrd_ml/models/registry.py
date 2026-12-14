"""Architecture registry: select models by name in YAML (``model.name``) without code changes."""

from __future__ import annotations

from torch import nn

from simxrd_ml.data.schema import TargetSpec
from simxrd_ml.models.baselines_nn import (
    CollaboratorCNN,
    IndependentPairedCNN,
    PeakTokenPaired,
    PhysicsHybrid,
    RawWindowPaired,
)
from simxrd_ml.models.paired_transformer import (
    BispectrumRegressor,
    EarlyFusion,
    GlobalCrossAttention,
    LocalCrossAttention,
    MultiLevelFusion,
    PooledFusion,
    TokenFusion,
)
from simxrd_ml.preprocessing.grid import AngularGrid

REGISTRY: dict[str, type[nn.Module]] = {
    "pooled_fusion": PooledFusion,  # A
    "early_fusion": EarlyFusion,  # B
    "bispectrum": BispectrumRegressor,  # C
    "token_fusion": TokenFusion,  # D1
    "local_xattn": LocalCrossAttention,  # D2
    "global_xattn": GlobalCrossAttention,  # D3
    "multilevel": MultiLevelFusion,  # E
    "physics_hybrid": PhysicsHybrid,  # F
    "raw_window": RawWindowPaired,  # G
    "peak_token": PeakTokenPaired,  # H
    "paired_cnn": IndependentPairedCNN,  # independent CNN (NOT Model C)
    "collab_cnn": CollaboratorCNN,  # collaborator's exact Model A / C
}
ALIASES = {"A": "pooled_fusion", "B": "early_fusion", "C": "bispectrum", "D1": "token_fusion", "D2": "local_xattn",
           "D3": "global_xattn", "E": "multilevel", "F": "physics_hybrid", "G": "raw_window",
           "H": "peak_token"}


def build_model(cfg: dict, targets: list[TargetSpec], src_grid: AngularGrid) -> nn.Module:
    name = ALIASES.get(cfg["name"], cfg["name"])
    if name not in REGISTRY:
        raise KeyError(f"Unknown model '{cfg['name']}'. Options: {sorted(REGISTRY)} or {sorted(ALIASES)}")
    model = REGISTRY[name](cfg, targets, src_grid)
    model.registry_name = name
    model.targets = list(targets)  # every model exposes its targets (prediction / unit conversion rely on it)
    return model


def count_parameters(model: nn.Module) -> dict[str, int]:
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return {"total": total, "trainable": trainable, "frozen": total - trainable}
