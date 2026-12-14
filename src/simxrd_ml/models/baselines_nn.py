"""Neural baselines that do NOT use the pretrained transformer.

G  RawWindowPaired      physical 0.5° windows of both raw patterns → per-window MLP → local conv → attention pool.
H  PeakTokenPaired      one token per ideal reflection: perturbed pattern resampled in apparent-strain coordinates.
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


def log_sin_resampler(src_grid: AngularGrid, n: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Linear-interpolation indices that resample a uniform-2θ pattern onto a uniform ln(sin θ) axis.

    Bragg: d = λ / (2 sin θ), so an isotropic lattice strain ε shifts every reflection by Δ ln(sin θ) = −ε:
    on this axis strain is a *translation*, independent of 2θ (no wavelength needed). Returns (i0, frac).
    """
    tt = torch.as_tensor(src_grid.values, dtype=torch.float64)
    s = torch.log(torch.sin(torch.deg2rad(tt / 2)))
    s_new = torch.linspace(float(s[0]), float(s[-1]), n, dtype=torch.float64)
    tt_new = 2 * torch.rad2deg(torch.asin(torch.exp(s_new)))
    pos = ((tt_new - src_grid.start) / src_grid.step).clamp(0, src_grid.n - 1)
    i0 = pos.floor().clamp(max=src_grid.n - 2).long()
    return i0, (pos - i0).float()


def gaussian_blur1d(x: torch.Tensor, sigma_pts: float) -> torch.Tensor:
    if sigma_pts <= 0:
        return x
    r = max(1, int(round(4 * sigma_pts)))
    k = torch.exp(-0.5 * (torch.arange(-r, r + 1, device=x.device, dtype=x.dtype) / sigma_pts) ** 2)
    return F.conv1d(x.unsqueeze(1), (k / k.sum()).view(1, 1, -1), padding=r).squeeze(1)


class RawWindowPaired(nn.Module):
    """Architecture G: lightweight paired raw-window model with the same physical windowing as the transformer.

    Ablation / extension switches (defaults reproduce the original G exactly):
    ``inputs`` (subset of ideal, pert, diff), ``norm`` (per-pattern max normalisation), ``use_pos`` (learned
    positional embedding), ``pool`` (attention | mean), ``conv_layers`` / ``conv_kernel`` / ``conv_dilations``,
    ``attn_layers`` (transformer encoder layers over window tokens), ``ideal_blur_deg`` (render the ideal sticks
    with a Gaussian of that sigma), ``axis`` (two_theta | log_sin; for log_sin use ``axis_points``,
    ``window_pts``, ``stride_pts``).
    """

    def __init__(self, cfg: dict, targets: list[TargetSpec], src_grid: AngularGrid):
        super().__init__()
        self.axis = cfg.get("axis", "two_theta")
        if self.axis == "log_sin":
            n = int(cfg.get("axis_points", 9600))
            i0, frac = log_sin_resampler(src_grid, n)
            self.register_buffer("rs_i0", i0, persistent=False)
            self.register_buffer("rs_frac", frac, persistent=False)
            self.window = int(cfg.get("window_pts", 96))
            self.stride = int(cfg.get("stride_pts", 48))
        elif self.axis == "two_theta":
            n = src_grid.n
            self.window = max(2, int(round(float(cfg.get("window_deg", 0.5)) / src_grid.step)))
            self.stride = max(1, int(round(float(cfg.get("stride_deg", 0.25)) / src_grid.step)))
        else:
            raise ValueError(f"Unknown axis {self.axis!r}")
        self.inputs = tuple(cfg.get("inputs", ("ideal", "pert", "diff")))
        if not self.inputs or set(self.inputs) - {"ideal", "pert", "diff"}:
            raise ValueError(f"inputs must be a non-empty subset of ideal/pert/diff, got {self.inputs}")
        self.norm = bool(cfg.get("norm", True))
        self.blur_pts = float(cfg.get("ideal_blur_deg", 0.0)) / src_grid.step
        T = (n - self.window) // self.stride + 1
        w = int(cfg.get("width", 64))
        self.local = mlp([len(self.inputs) * self.window, w, w], dropout=float(cfg.get("dropout", 0.1)))
        self.use_pos = bool(cfg.get("use_pos", True))
        self.pos = nn.Parameter(torch.zeros(T, w), requires_grad=self.use_pos)
        k = int(cfg.get("conv_kernel", 5))
        n_conv = int(cfg.get("conv_layers", 2))
        dil = list(cfg.get("conv_dilations") or [1] * n_conv)
        if len(dil) != n_conv:
            raise ValueError("conv_dilations must have one entry per conv layer")
        self.convs = nn.ModuleList([nn.Conv1d(w, w, k, padding="same", dilation=int(d)) for d in dil])
        n_attn = int(cfg.get("attn_layers", 0))
        self.attn = None
        if n_attn > 0:
            layer = nn.TransformerEncoderLayer(w, int(cfg.get("attn_heads", 4)), 2 * w, dropout=float(cfg.get("dropout", 0.1)),
                                               batch_first=True, norm_first=True, activation="gelu")
            self.attn = nn.TransformerEncoder(layer, n_attn, enable_nested_tensor=False)
        self.pool_kind = cfg.get("pool", "attention")
        self.pool = AttentionPool(w, 2) if self.pool_kind == "attention" else None
        self.out = mlp([2 * w if self.pool is not None else w, w])
        self.head = OutputHead(w, targets, cfg.get("probabilistic", False))
        self.num_tokens = T

    def _prep(self, y: torch.Tensor, blur: float = 0.0) -> torch.Tensor:
        y = y.float()
        if self.norm:
            y = _max_norm(y)
        y = gaussian_blur1d(y, blur)
        if blur > 0 and self.norm:
            y = _max_norm(y)
        if self.axis == "log_sin":
            a, b = y[:, self.rs_i0], y[:, self.rs_i0 + 1]
            y = a + (b - a) * self.rs_frac
        return y

    def forward(self, batch):
        xi, xp = self._prep(batch["ideal"], self.blur_pts), self._prep(batch["perturbed"])
        wi = xi.unfold(-1, self.window, self.stride)
        wp = xp.unfold(-1, self.window, self.stride)
        parts = {"ideal": wi, "pert": wp, "diff": wp - wi}
        h = self.local(torch.cat([parts[k] for k in self.inputs], -1) * 5.0)
        if self.use_pos:
            h = h + self.pos
        for c in self.convs:
            h = h + F.gelu(c(h.transpose(1, 2))).transpose(1, 2)
        if self.attn is not None:
            h = self.attn(h)
        pooled = self.pool(h) if self.pool is not None else h.mean(1)
        return self.head(self.out(pooled))


class PeakTokenPaired(nn.Module):
    """Architecture H: one token per ideal reflection, in strain coordinates.

    The ideal channel is a stick pattern, so the reflection positions 2θ_k are known. For the K strongest
    reflections the perturbed pattern is resampled around 2θ_k on a uniform grid of *apparent strain*
    e ∈ [−e_max, e_max], i.e. at 2θ_k − 2 e tan θ_k (rad): a reflection whose plane spacing changed by ε_hkl
    appears centred at e = ε_hkl whatever its angle. Each token also sees the (slightly blurred) ideal pattern on
    the same grid (neighbouring reflections / overlaps), its intensity and angle. Tokens exchange information
    through a small transformer (the target is a dispersion statistic over reflections) and are attention-pooled.
    """

    def __init__(self, cfg: dict, targets: list[TargetSpec], src_grid: AngularGrid):
        super().__init__()
        self.K = int(cfg.get("max_peaks", 64))
        self.M = int(cfg.get("strain_points", 129))
        self.e_max = float(cfg.get("strain_max", 0.02))
        self.start, self.step, self.n = float(src_grid.start), float(src_grid.step), int(src_grid.n)
        self.ideal_blur_pts = float(cfg.get("ideal_blur_pts", 1.5))
        self.use_ideal_window = bool(cfg.get("use_ideal_window", True))
        self.peak_source = cfg.get("peak_source", "topk")  # topk: stick reference; nms: local maxima (broadened ref.)
        self.nms_pts = int(cfg.get("nms_pts", 7))
        self.coord = cfg.get("coord", "strain")  # strain: e-grid scaled by tan θ; two_theta: fixed ±window_deg
        self.window_deg = float(cfg.get("window_deg", 1.0))
        self.use_scalars = bool(cfg.get("use_scalars", True))
        if self.peak_source not in ("topk", "nms", "reflections") or self.coord not in ("strain", "two_theta"):
            raise ValueError("peak_source must be topk|nms|reflections and coord strain|two_theta")
        # reflections: tokens are the indexed reference reflections supplied by the dataset (data.reflections);
        # use_sensitivity adds d(eps_hkl)/d(cell parameters), i.e. which lattice directions each reflection probes.
        self.use_sensitivity = bool(cfg.get("use_sensitivity", self.peak_source == "reflections"))
        if self.use_sensitivity and self.peak_source != "reflections":
            raise ValueError("use_sensitivity needs peak_source=reflections")
        w = int(cfg.get("width", 128))
        drop = float(cfg.get("dropout", 0.1))
        self.register_buffer("e_grid", torch.linspace(-self.e_max, self.e_max, self.M), persistent=False)
        self.n_freq = 6
        n_scalar = 2 + 2 * self.n_freq + (6 if self.use_sensitivity else 0)
        self.token = mlp([self.M * (2 if self.use_ideal_window else 1) + n_scalar, 2 * w, w], dropout=drop)
        n_attn = int(cfg.get("attn_layers", 2))
        self.attn = None
        if n_attn > 0:
            layer = nn.TransformerEncoderLayer(w, int(cfg.get("attn_heads", 4)), 2 * w, dropout=drop, batch_first=True,
                                               norm_first=True, activation="gelu")
            self.attn = nn.TransformerEncoder(layer, n_attn, enable_nested_tensor=False)
        self.pool = AttentionPool(w, 2)
        self.out = mlp([2 * w, w])
        self.head = OutputHead(w, targets, cfg.get("probabilistic", False))
        # readout = "lsq": Bragg least-squares readout. Every reflection token proposes its own plane strain e_r and
        # a confidence c_r; the cell strains x solve the weighted least-squares problem  min_x sum_r c_r (e_r - J_r x)^2
        # with J_r = d(eps_hkl)/d(cell parameters) from the reference. The pooled head adds a (zero-initialised)
        # correction for what the linearisation misses. Interpretable: e_r and c_r can be inspected per reflection.
        self.readout = cfg.get("readout", "pooled")
        if self.readout not in ("pooled", "lsq"):
            raise ValueError("readout must be pooled|lsq")
        if self.readout == "lsq":
            cols = {"strain_a": 0, "strain_b": 1, "strain_c": 2, "delta_alpha": 3, "delta_beta": 4, "delta_gamma": 5}
            names = [t.name for t in targets]
            if not self.use_sensitivity or any(n not in cols for n in names) or len({t.scale for t in targets}) != 1 \
                    or any(n.startswith("delta_") for n in names):
                raise ValueError("readout=lsq needs peak_source=reflections with sensitivities and targets among "
                                 "strain_a/b/c on one scale")
            self.register_buffer("lsq_cols", torch.tensor([cols[n] for n in names]), persistent=False)
            self.peak_strain = nn.Linear(w, 2)
            nn.init.zeros_(self.head.mean.weight)
            nn.init.zeros_(self.head.mean.bias)

    def _lsq(self, h: torch.Tensor, valid: torch.Tensor, sens: torch.Tensor) -> torch.Tensor:
        e, c = self.peak_strain(h).float().unbind(-1)  # (B, K) plane strain (model space) and confidence logit
        c = F.softplus(c) * valid + 1e-6
        J = sens.float()[..., self.lsq_cols]  # (B, K, T)
        A = torch.einsum("bk,bki,bkj->bij", c, J, J)
        A = A + 1e-4 * A.diagonal(dim1=-2, dim2=-1).mean(-1)[:, None, None] * torch.eye(J.shape[-1], device=J.device)
        rhs = torch.einsum("bk,bki,bk->bi", c, J, e)
        x = torch.linalg.solve(A, rhs)
        # classical least-squares covariance: weighted residual variance of the per-reflection strains times the
        # inverse normal matrix. Model space, no extra parameters; reported as out["lsq_var"], not used by any loss.
        res = e - torch.einsum("bki,bi->bk", J, x)
        s2 = (c * res**2).sum(1) / (c * valid).sum(1).clamp_min(1e-6)
        self._lsq_var = (s2[:, None] * torch.linalg.inv(A).diagonal(dim1=-2, dim2=-1)).detach()
        return x

    @staticmethod
    def _sample(y: torch.Tensor, pos: torch.Tensor) -> torch.Tensor:
        """Linear interpolation of y (B, N) at fractional bin positions pos (B, K, M); zero outside the grid."""
        n = y.shape[-1]
        inside = (pos >= 0) & (pos <= n - 1)
        p = pos.clamp(0, n - 1)
        i0 = p.floor().clamp(max=n - 2).long()
        f = p - i0
        b, k, m = pos.shape
        flat = i0.reshape(b, k * m)
        a = y.gather(1, flat).reshape(b, k, m)
        c = y.gather(1, flat + 1).reshape(b, k, m)
        return (a + (c - a) * f) * inside

    def forward(self, batch):
        xi, xp = _max_norm(batch["ideal"].float()), _max_norm(batch["perturbed"].float())
        k = min(self.K, xi.shape[-1])
        cand = xi
        if self.peak_source == "nms":  # local maxima of a broadened reference (non-maximum suppression)
            r = self.nms_pts
            cand = torch.where(xi >= F.max_pool1d(xi.unsqueeze(1), 2 * r + 1, 1, r).squeeze(1), xi, torch.zeros_like(xi))
            cand = torch.where(cand > 0.01, cand, torch.zeros_like(cand))
        if self.peak_source == "reflections":
            if "refl_tt" not in batch:
                raise KeyError("peak_source=reflections needs data.reflections (indexed reference reflections)")
            inten, valid = batch["refl_weight"].float(), batch["refl_mask"]
            idx = (batch["refl_tt"].float() - self.start) / self.step  # fractional bin of each reflection
        else:
            inten, idx = cand.topk(k, dim=-1)  # (B, K)
            valid = inten > 0
        theta = torch.deg2rad((self.start + self.step * idx.float()) / 2)  # (B, K)
        if self.coord == "strain":
            shift_bins = (-2.0 * torch.rad2deg(torch.tan(theta)) / self.step).unsqueeze(-1) * self.e_grid  # (B, K, M)
        else:  # same peak-centred tokens, but a fixed 2θ window (no tan θ scaling): isolates the coordinate choice
            shift_bins = (-self.window_deg / self.step / self.e_max) * self.e_grid.expand(*theta.shape, -1)
        pos = idx.float().unsqueeze(-1) + shift_bins
        feats = [self._sample(xp, pos)]
        if self.use_ideal_window:
            feats.append(self._sample(_max_norm(gaussian_blur1d(xi, self.ideal_blur_pts)), pos))
        freqs = 2.0 ** torch.arange(self.n_freq, device=theta.device, dtype=theta.dtype)
        ang = theta.unsqueeze(-1) * freqs  # θ ≤ π/4, a few octaves resolve neighbouring reflections
        scal = torch.cat([inten.unsqueeze(-1), torch.tan(theta).unsqueeze(-1), torch.sin(ang), torch.cos(ang)], -1)
        if not self.use_scalars:
            scal = torch.zeros_like(scal)
        if self.use_sensitivity:
            scal = torch.cat([scal, batch["refl_sens"].float()], -1)
        h = self.token(torch.cat([f * 5.0 for f in feats] + [scal], -1))
        any_valid = valid.any(1, keepdim=True)
        valid = torch.where(any_valid, valid, torch.ones_like(valid))  # degenerate all-zero ideal: keep finite
        if self.attn is not None:
            h = self.attn(h, src_key_padding_mask=~valid)
        out = self.head(self.out(self.pool(h, valid)))
        if self.readout == "lsq":
            out["pred"] = out["pred"] + self._lsq(h, valid, batch["refl_sens"])
            out["lsq_var"] = self._lsq_var
        return out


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
