"""Paired ideal/perturbed models built on the (grid-adapted) pretrained XRD transformer.

All models take a batch dict with raw native-grid patterns ``ideal`` and ``perturbed`` (B, n_src) and return
``{"pred": (B, K)[, "var": (B, K)]}`` in model space. Shared-weight encoding: ideal and perturbed patterns are
encoded in a single concatenated pass. If the batch carries ``cached`` features (frozen backbone only), the
encoder is skipped.

A  PooledFusion        concat(z0, z1, z1 - z0, z0 * z1) of pooled embeddings → MLP
B  EarlyFusion         one joint encoder pass; the reference enters at the tokenizer (expand | projection | ref_diff)
C  BispectrumRegressor predicted active bispectrum coefficients (cube-root or raw space) of both patterns
D1 TokenFusion         token-wise comparisons before pooling → width-w reduction → learned attention pooling
D2 LocalCrossAttention perturbed tokens attend to ideal tokens within ±radius (banded, no dense T×T scores)
D3 GlobalCrossAttention dense cross-attention reference (cost O(T²))
E  MultiLevelFusion    token comparisons at several depths with learned softmax layer weights
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import nn

from simxrd_ml.data.schema import TargetSpec
from simxrd_ml.models.backbone_factory import backbone_is_trainable, build_backbone
from simxrd_ml.models.heads import AttentionPool, OutputHead, comparative_features, mlp, n_comparative
from simxrd_ml.preprocessing.grid import AngularGrid


class PairedBackboneModel(nn.Module):
    feature_layers: tuple[str, ...] = ("pooled",)

    def __init__(self, cfg: dict, targets: list[TargetSpec], src_grid: AngularGrid):
        super().__init__()
        self.cfg = cfg
        self.targets = targets
        self.backbone = build_backbone(cfg.get("backbone", {}), src_grid)
        self.D = self.backbone.d_model
        # Residual-stream tokens are not layer-normalized in the pre-LN blocks; normalize before comparing.
        self.token_norm = nn.LayerNorm(self.D, elementwise_affine=False)

    @property
    def token_valid(self) -> torch.Tensor:
        return self.backbone.token_valid

    def encode_pair(self, batch: dict) -> tuple[dict, dict]:
        cached = batch.get("cached")
        if cached is not None:
            return cached["ideal"], cached["perturbed"]
        y = torch.cat([batch["ideal"], batch["perturbed"]], 0)
        if backbone_is_trainable(self.backbone):
            f = self.backbone.encode(y, self.feature_layers)
        else:
            with torch.no_grad():
                f = self.backbone.encode(y, self.feature_layers)
        B = batch["ideal"].shape[0]
        f0 = {k: v[:B] for k, v in f.items() if k in self.feature_layers}
        f1 = {k: v[B:] for k, v in f.items() if k in self.feature_layers}
        return f0, f1

    def new_parameters(self) -> list[nn.Parameter]:
        bb = {id(p) for p in self.backbone.parameters()}
        return [p for p in self.parameters() if id(p) not in bb and p.requires_grad]

    def parameter_groups(self) -> dict[str, list[nn.Parameter]]:
        g = self.backbone.encoder.parameter_groups()
        g["adapter"] = [p for p in self.backbone.adapter_parameters() if p.requires_grad]
        g["new"] = self.new_parameters()
        return g


class PooledFusion(PairedBackboneModel):
    """Architecture A. ``ops`` defaults to (ref, pert, diff, prod) = concat(z0, z1, z1-z0, z0*z1)."""

    feature_layers = ("pooled",)

    def __init__(self, cfg, targets, src_grid):
        super().__init__(cfg, targets, src_grid)
        self.ops = tuple(cfg.get("ops", ("ref", "pert", "diff", "prod")))
        hidden = int(cfg.get("hidden", 256))
        self.mlp = mlp([n_comparative(self.ops) * self.D, hidden], dropout=float(cfg.get("dropout", 0.1)))
        self.head = OutputHead(hidden, targets, cfg.get("probabilistic", False))

    def forward(self, batch):
        f0, f1 = self.encode_pair(batch)
        return self.head(self.mlp(comparative_features(f0["pooled"], f1["pooled"], self.ops)))


class TokenFusion(PairedBackboneModel):
    """Architecture D1 (token-level comparison before pooling)."""

    def __init__(self, cfg, targets, src_grid):
        super().__init__(cfg, targets, src_grid)
        layer = cfg.get("layer", "tokens")
        self.layer = f"block{self.backbone.encoder.spec.n_self_layer}" if layer == "tokens" else layer
        self.feature_layers = (self.layer,)
        self.ops = tuple(cfg.get("ops", ("concat", "diff", "absdiff", "prod")))
        w = int(cfg.get("width", 64))
        T = self.backbone.num_tokens
        self.reduce = mlp([n_comparative(self.ops) * self.D, w, w], dropout=float(cfg.get("dropout", 0.1)))
        self.pos = nn.Parameter(torch.zeros(T, w))  # learned angular position offset (tokens already carry PE)
        self.local_conv = nn.Conv1d(w, w, kernel_size=int(cfg.get("conv_kernel", 3)), padding="same") \
            if cfg.get("conv_kernel", 3) else None
        self.pool = AttentionPool(w, n_heads=int(cfg.get("pool_heads", 2)))
        self.out = mlp([w * int(cfg.get("pool_heads", 2)), w], dropout=float(cfg.get("dropout", 0.1)))
        self.head = OutputHead(w, targets, cfg.get("probabilistic", False))

    def token_features(self, t0, t1):
        h = self.reduce(comparative_features(t0, t1, self.ops)) + self.pos
        if self.local_conv is not None:
            h = h + F.gelu(self.local_conv(h.transpose(1, 2))).transpose(1, 2)
        return h

    def forward(self, batch):
        f0, f1 = self.encode_pair(batch)
        h = self.token_features(self.token_norm(f0[self.layer]), self.token_norm(f1[self.layer]))
        return self.head(self.out(self.pool(h, self.token_valid)))


def banded_cross_attention(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, radius: int, n_heads: int,
                           key_valid: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Local cross-attention: query token i attends to keys i-radius..i+radius only.

    q, k, v: (B, T, C). key_valid: (T,) bool. Memory O(B·T·(2r+1)·C); no T×T matrices.
    Returns (attended (B, T, C), expected offset (B, T, H) in tokens, attention weights (B, T, H, 2r+1)).
    """
    B, T, C = q.shape
    H = n_heads
    hd = C // H
    n = 2 * radius + 1
    kp = F.pad(k, (0, 0, radius, radius))
    vp = F.pad(v, (0, 0, radius, radius))
    kw = kp.unfold(1, n, 1)  # (B, T, C, n)
    vw = vp.unfold(1, n, 1)
    qh = q.view(B, T, H, hd)
    kh = kw.reshape(B, T, H, hd, n)
    vh = vw.reshape(B, T, H, hd, n)
    scores = torch.einsum("bthd,bthdn->bthn", qh, kh) / math.sqrt(hd)
    idx = torch.arange(T, device=q.device)[:, None] + torch.arange(-radius, radius + 1, device=q.device)[None, :]
    ok = (idx >= 0) & (idx < T)
    if key_valid is not None:
        ok = ok & key_valid[idx.clamp(0, T - 1)]
    ok_any = ok.any(-1, keepdim=True)
    ok = ok | ~ok_any  # a query with no valid key attends uniformly (outputs then masked downstream)
    scores = scores.masked_fill(~ok[None, :, None, :], float("-inf"))
    w = torch.softmax(scores, dim=-1)
    att = torch.einsum("bthn,bthdn->bthd", w, vh).reshape(B, T, C)
    offsets = torch.arange(-radius, radius + 1, device=q.device, dtype=q.dtype)
    exp_off = torch.einsum("bthn,n->bth", w, offsets)
    return att, exp_off, w


class LocalCrossAttention(TokenFusion):
    """Architecture D2. Reuses D1's pooling/head; token features come from banded cross-attention."""

    def __init__(self, cfg, targets, src_grid):
        cfg = {**cfg, "ops": ("pert",)}
        super().__init__(cfg, targets, src_grid)
        w = int(cfg.get("width", 64))
        self.radius = int(cfg.get("radius", 2))
        self.heads = int(cfg.get("xattn_heads", 4))
        self.bidirectional = bool(cfg.get("bidirectional", False))
        self.q = nn.Linear(self.D, w)
        self.k = nn.Linear(self.D, w)
        self.v = nn.Linear(self.D, w)
        n_dirs = 2 if self.bidirectional else 1
        self.reduce = mlp([n_dirs * (3 * w + self.heads), w, w], dropout=float(cfg.get("dropout", 0.1)))

    def _direction(self, ta, tb):
        """Tokens of tb (queries) attend to ta (keys)."""
        qb, kb = self.q(tb), self.v(tb)
        att, off, _ = banded_cross_attention(qb, self.k(ta), self.v(ta), self.radius, self.heads, self.token_valid)
        return torch.cat([kb, att, kb - att, off], -1)

    def token_features(self, t0, t1):
        feats = [self._direction(t0, t1)]
        if self.bidirectional:
            feats.append(self._direction(t1, t0))
        h = self.reduce(torch.cat(feats, -1)) + self.pos
        if self.local_conv is not None:
            h = h + F.gelu(self.local_conv(h.transpose(1, 2))).transpose(1, 2)
        return h


class GlobalCrossAttention(TokenFusion):
    """Architecture D3: dense cross-attention (perturbed queries, reference keys)."""

    def __init__(self, cfg, targets, src_grid):
        cfg = {**cfg, "ops": ("pert",)}
        super().__init__(cfg, targets, src_grid)
        w = int(cfg.get("width", 64))
        self.proj = nn.Linear(self.D, w)
        self.xattn = nn.MultiheadAttention(w, int(cfg.get("xattn_heads", 4)), batch_first=True)
        self.reduce = mlp([3 * w, w, w], dropout=float(cfg.get("dropout", 0.1)))

    def token_features(self, t0, t1):
        a, b = self.proj(t0), self.proj(t1)
        kpm = None if bool(self.token_valid.all()) else (~self.token_valid).unsqueeze(0).expand(b.shape[0], -1)
        att, _ = self.xattn(b, a, a, key_padding_mask=kpm, need_weights=False)
        h = self.reduce(torch.cat([b, att, b - att], -1)) + self.pos
        if self.local_conv is not None:
            h = h + F.gelu(self.local_conv(h.transpose(1, 2))).transpose(1, 2)
        return h


class MultiLevelFusion(PairedBackboneModel):
    """Architecture E: token comparisons at several depths, softmax-weighted (weights are reported)."""

    def __init__(self, cfg, targets, src_grid):
        super().__init__(cfg, targets, src_grid)
        self.feature_layers = tuple(cfg.get("layers", ("tokenizer", "block3", "block6", "block9", "block12")))
        w = int(cfg.get("width", 64))
        self.ops = tuple(cfg.get("ops", ("diff", "absdiff", "prod")))
        self.proj = nn.ModuleDict({k: nn.Linear(n_comparative(self.ops) * self.D, w) for k in self.feature_layers})
        self.layer_logits = nn.Parameter(torch.zeros(len(self.feature_layers)))
        T = self.backbone.num_tokens
        self.pos = nn.Parameter(torch.zeros(T, w))
        self.post = mlp([w, w], dropout=float(cfg.get("dropout", 0.1)))
        self.pool = AttentionPool(w, 2)
        self.out = mlp([2 * w, w])
        self.head = OutputHead(w, targets, cfg.get("probabilistic", False))

    def layer_weights(self) -> dict[str, float]:
        return dict(zip(self.feature_layers, torch.softmax(self.layer_logits, 0).tolist()))

    def forward(self, batch):
        f0, f1 = self.encode_pair(batch)
        wts = torch.softmax(self.layer_logits, 0)
        h = sum(wts[i] * self.proj[k](comparative_features(self.token_norm(f0[k]), self.token_norm(f1[k]), self.ops)) for i, k in enumerate(self.feature_layers))
        h = self.post(F.gelu(h) + self.pos)
        return self.head(self.out(self.pool(h, self.token_valid)))


class BispectrumRegressor(PairedBackboneModel):
    """Architecture C: active bispectrum coefficients (cube-root space by default) of both patterns.

    The pretrained bispectrum head is a bias-free linear map of the pooled embedding, so these features carry no
    information beyond z; they impose a crystallographically meaningful basis. ``space='raw'`` cubes the outputs
    (sign(x)|x|³) to return to physical bispectrum units. ``mode='aux'`` concatenates with pooled fusion.
    """

    feature_layers = ("head_active", "pooled")

    def __init__(self, cfg, targets, src_grid):
        super().__init__(cfg, targets, src_grid)
        self.space = cfg.get("space", "cuberoot")
        self.mode = cfg.get("mode", "only")
        n = self.backbone.encoder.model.head.linear.out_features if hasattr(self.backbone.encoder.model.head, "linear") \
            else self.backbone.encoder.model.head.out_features
        self.norm = nn.LayerNorm(3 * n)
        in_dim = 3 * n + (4 * self.D if self.mode == "aux" else 0)
        hidden = int(cfg.get("hidden", 256))
        self.mlp = mlp([in_dim, hidden], dropout=float(cfg.get("dropout", 0.1)))
        self.head = OutputHead(hidden, targets, cfg.get("probabilistic", False))

    def forward(self, batch):
        f0, f1 = self.encode_pair(batch)
        b0, b1 = f0["head_active"], f1["head_active"]
        if self.space == "raw":
            b0, b1 = b0.sign() * b0.abs().pow(3), b1.sign() * b1.abs().pow(3)
        h = self.norm(torch.cat([b0, b1, b1 - b0], -1))
        if self.mode == "aux":
            z0, z1 = f0["pooled"], f1["pooled"]
            h = torch.cat([h, z0, z1, z1 - z0, z0 * z1], -1)
        return self.head(self.mlp(h))


class EarlyFusion(PairedBackboneModel):
    """Architecture B: the reference pattern enters at the tokenizer; one joint encoder pass per pair.

    fusion='expand'    : first local-MLP layer acts on [x_p, x_p - x_i] with the difference weights zero-initialised
                         (weight-preserving expansion; at init = pretrained model on the perturbed pattern).
    fusion='projection': learnable paired-input projection x = x_p + P([x_i, x_p]) per window, zero-init P.
    fusion='ref_diff'  : reference tokens + bias-free zero-init MLP of the window difference (at init = pretrained
                         model on the reference pattern).
    For identical inputs the 'expand' and 'ref_diff' representations are independent of the fusion weights.
    Requires a window-sampler front-end (G-A/G-B/G-C).
    """

    def __init__(self, cfg, targets, src_grid):
        super().__init__(cfg, targets, src_grid)
        bb = self.backbone
        if bb.cfg.method not in ("full_grid", "observed_range", "coverage_mask"):
            raise ValueError("EarlyFusion requires grid adapter G-A, G-B or G-C")
        win = bb.encoder.spec.window_size
        lin0 = bb.encoder.model.tokenizer.local_processor[0]
        self.fusion = cfg.get("fusion", "expand")
        if self.fusion == "expand":
            self.wd = nn.Linear(win, lin0.out_features, bias=False)
            nn.init.zeros_(self.wd.weight)
        elif self.fusion == "projection":
            self.proj = nn.Linear(2 * win, win, bias=False)
            nn.init.zeros_(self.proj.weight)
        elif self.fusion == "ref_diff":
            self.diff = nn.Sequential(nn.Linear(win, 2 * self.D, bias=False), nn.GELU(), nn.Linear(2 * self.D, self.D, bias=False))
            nn.init.zeros_(self.diff[2].weight)
        else:
            raise ValueError(self.fusion)
        hidden = int(cfg.get("hidden", 256))
        self.mlp = mlp([self.D, hidden], dropout=float(cfg.get("dropout", 0.1)))
        self.head = OutputHead(hidden, targets, cfg.get("probabilistic", False))

    def joint_local_pe(self, yi, yp):
        bb = self.backbone
        tok = bb.encoder.model.tokenizer
        wi = bb.front(bb.normalizer(yi))
        wp = bb.front(bb.normalizer(yp))
        lp = tok.local_processor
        if self.fusion == "expand":
            local = lp[2](lp[1](lp[0](wp) + self.wd(wp - wi)))
        elif self.fusion == "projection":
            local = lp(wp + self.proj(torch.cat([wi, wp], -1)))
        else:
            local = lp(wi) + self.diff(wp - wi)
        if bb.missing is not None:
            local = local + (1.0 - bb.front.coverage)[None, :, None] * bb.missing
        return local + tok.pos_encoding.index_select(0, bb.token_idx).unsqueeze(0)

    def forward(self, batch):
        bb = self.backbone
        lpe = self.joint_local_pe(batch["ideal"], batch["perturbed"])
        f = bb.encoder.forward_features(None, ("pooled",), token_mask=bb.key_mask(lpe.shape[0]), local_pe=lpe)
        return self.head(self.mlp(f["pooled"]))
