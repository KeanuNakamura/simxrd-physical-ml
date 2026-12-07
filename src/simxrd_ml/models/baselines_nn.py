"""Neural baselines that do NOT use the pretrained transformer.

G  RawWindowPaired      physical 0.5° windows of both raw patterns → per-window MLP → local conv → attention pool.
   IndependentPairedCNN an independent 2/3-channel 1D CNN written for this project. It is NOT the collaborator's
                        Model C and must never be reported as such.
   CollaboratorCNN      the collaborator's exact ``StrainCNN`` (Model A, 1 channel) / ``StrainCNNModelC`` (Model C,
                        2 channels), imported unmodified from references/model_c/model_baseline/. Input: raw
                        patterns (no normalization, as in the reference training script); output: strain × 100.
F  PhysicsHybrid        MLP on standardized physics features (+ optional pooled pretrained fusion features).
"""

from __future__ import annotations

import importlib
import sys

import torch
import torch.nn.functional as F
from torch import nn

from simxrd_ml.data.schema import TargetSpec
from simxrd_ml.models.heads import AttentionPool, OutputHead, mlp
from simxrd_ml.preprocessing.grid import AngularGrid
from simxrd_ml.utils.io import project_root, sha256_file


def _max_norm(y: torch.Tensor) -> torch.Tensor:
    m = y.amax(-1, keepdim=True)
    return torch.where(m > 0, y / torch.where(m > 0, m, torch.ones_like(m)), torch.zeros_like(y))


class RawWindowPaired(nn.Module):
    """Architecture G: lightweight paired raw-window model with the same physical windowing as the transformer."""

    def __init__(self, cfg: dict, targets: list[TargetSpec], src_grid: AngularGrid):
        super().__init__()
        self.window = max(2, int(round(float(cfg.get("window_deg", 0.5)) / src_grid.step)))
        self.stride = max(1, int(round(float(cfg.get("stride_deg", 0.25)) / src_grid.step)))
        T = (src_grid.n - self.window) // self.stride + 1
        w = int(cfg.get("width", 64))
        self.local = mlp([3 * self.window, w, w], dropout=float(cfg.get("dropout", 0.1)))
        self.pos = nn.Parameter(torch.zeros(T, w))
        k = int(cfg.get("conv_kernel", 5))
        self.convs = nn.ModuleList([nn.Conv1d(w, w, k, padding="same") for _ in range(int(cfg.get("conv_layers", 2)))])
        self.pool = AttentionPool(w, 2)
        self.out = mlp([2 * w, w])
        self.head = OutputHead(w, targets, cfg.get("probabilistic", False))
        self.num_tokens = T

    def forward(self, batch):
        xi, xp = _max_norm(batch["ideal"].float()), _max_norm(batch["perturbed"].float())
        wi = xi.unfold(-1, self.window, self.stride)
        wp = xp.unfold(-1, self.window, self.stride)
        h = self.local(torch.cat([wi, wp, wp - wi], -1) * 5.0) + self.pos
        for c in self.convs:
            h = h + F.gelu(c(h.transpose(1, 2))).transpose(1, 2)
        return self.head(self.out(self.pool(h)))


class IndependentPairedCNN(nn.Module):
    """Independent paired 1D CNN baseline (project-specific, not the collaborator's Model C)."""

    def __init__(self, cfg: dict, targets: list[TargetSpec], src_grid: AngularGrid):
        super().__init__()
        self.diff_channel = bool(cfg.get("diff_channel", True))
        c_in = 3 if self.diff_channel else 2
        ch = list(cfg.get("channels", (16, 32, 64, 64)))
        layers, prev = [], c_in
        for i, c in enumerate(ch):
            layers += [nn.Conv1d(prev, c, kernel_size=7 if i == 0 else 5, padding="same"), nn.GELU()]
            if i < len(ch) - 1:
                layers.append(nn.AvgPool1d(2))
            prev = c
        self.features = nn.Sequential(*layers, nn.AdaptiveAvgPool1d(int(cfg.get("pooled_len", 32))), nn.Flatten())
        hidden = int(cfg.get("hidden", 64))
        self.fc = mlp([prev * int(cfg.get("pooled_len", 32)), hidden], dropout=float(cfg.get("dropout", 0.1)))
        self.head = OutputHead(hidden, targets, cfg.get("probabilistic", False))

    def forward(self, batch):
        xi, xp = _max_norm(batch["ideal"].float()), _max_norm(batch["perturbed"].float())
        chans = [xi, xp] + ([(xp - xi) * 5.0] if self.diff_channel else [])
        return self.head(self.fc(self.features(torch.stack(chans, 1))))


def load_collaborator_classes():
    """Import the collaborator's unmodified classes from references/model_c/model_baseline."""
    root = project_root() / "references" / "model_c"
    if not (root / "model_baseline" / "strain_cnn_model_c.py").exists():
        raise FileNotFoundError(f"Collaborator reference code not found under {root}")
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    a = importlib.import_module("model_baseline.strain_cnn_v1")
    c = importlib.import_module("model_baseline.strain_cnn_model_c")
    return a.StrainCNN, c.StrainCNNModelC


class CollaboratorCNN(nn.Module):
    """Wrapper around the collaborator's exact Model A / Model C (scaled-target, unconstrained output).

    ``checkpoint``: optional path to the collaborator's ``best_model.pt`` (state dict under 'model_state_dict',
    target_scale 100). Strict loading; the expected trainable parameter counts are 537,441 (A) / 537,553 (C).
    ``checkpoint_sha256``: the SHA256 the collaborator gave for that file. The file is not published with a
    pinned hash, so a run without it records the computed hash in ``checkpoint_meta`` but cannot claim the
    file was verified against its author.
    """

    EXPECTED_PARAMS = {"A": 537441, "C": 537553}

    def __init__(self, cfg: dict, targets: list[TargetSpec], src_grid: AngularGrid):
        super().__init__()
        if len(targets) != 1 or targets[0].name != "strain_rms" or targets[0].scale != 100.0:
            raise ValueError("Collaborator CNNs predict strain_rms with target scale 100 only")
        if src_grid.n != 3500:
            raise ValueError("Collaborator CNNs were defined for 3500-point inputs")
        self.kind = cfg.get("kind", "C").upper()
        StrainCNN, StrainCNNModelC = load_collaborator_classes()
        self.net = StrainCNNModelC() if self.kind == "C" else StrainCNN()
        n = sum(p.numel() for p in self.net.parameters() if p.requires_grad)
        if n != self.EXPECTED_PARAMS[self.kind]:
            raise RuntimeError(f"Model {self.kind} has {n} params, expected {self.EXPECTED_PARAMS[self.kind]}")
        ckpt = cfg.get("checkpoint")
        if ckpt:
            digest = sha256_file(ckpt)
            expected = cfg.get("checkpoint_sha256")
            if expected and digest.lower() != str(expected).lower():
                raise ValueError(f"SHA256 mismatch for {ckpt}: {digest} != {expected}")
            state = torch.load(ckpt, map_location="cpu", weights_only=True)
            if float(state.get("target_scale", 100.0)) != 100.0:
                raise ValueError("Unexpected target scale in collaborator checkpoint")
            self.net.load_state_dict(state["model_state_dict"], strict=True)
            self.checkpoint_meta = {k: state[k] for k in ("epoch", "val_mae", "val_rmse") if k in state}
            self.checkpoint_meta.update(sha256=digest, sha256_verified=bool(expected))

    def forward(self, batch):
        if self.kind == "C":
            x = torch.stack([batch["ideal"].float(), batch["perturbed"].float()], 1)
        else:
            x = batch["perturbed"].float().unsqueeze(1)
        y, _ = self.net(x)
        return {"pred": y}


class PhysicsHybrid(nn.Module):
    """Architecture F: physics features (precomputed per pair, label-free) ± pooled pretrained fusion."""

    def __init__(self, cfg: dict, targets: list[TargetSpec], src_grid: AngularGrid):
        super().__init__()
        from simxrd_ml.physics.alignment import FEATURE_NAMES

        self.n_phys = len(FEATURE_NAMES)
        self.register_buffer("mu", torch.zeros(self.n_phys))
        self.register_buffer("sd", torch.ones(self.n_phys))
        self.use_backbone = bool(cfg.get("use_backbone", True))
        in_dim = self.n_phys
        if self.use_backbone:
            from simxrd_ml.models.paired_transformer import PooledFusion

            self.learned = PooledFusion({**cfg, "hidden": int(cfg.get("hidden", 128))}, targets, src_grid)
            in_dim += int(cfg.get("hidden", 128))
            self.backbone = self.learned.backbone
        hidden = int(cfg.get("hidden", 128))
        self.mlp = mlp([in_dim, hidden, hidden], dropout=float(cfg.get("dropout", 0.1)))
        self.head = OutputHead(hidden, targets, cfg.get("probabilistic", False))

    def set_feature_stats(self, mu: torch.Tensor, sd: torch.Tensor) -> None:
        self.mu.copy_(mu)
        self.sd.copy_(torch.clamp(sd, min=1e-8))

    def forward(self, batch):
        h = (batch["phys"].float() - self.mu) / self.sd
        if self.use_backbone:
            f0, f1 = self.learned.encode_pair(batch)
            z0, z1 = f0["pooled"], f1["pooled"]
            h = torch.cat([h, self.learned.mlp(torch.cat([z0, z1, z1 - z0, z0 * z1], -1))], -1)
        return self.head(self.mlp(h))
