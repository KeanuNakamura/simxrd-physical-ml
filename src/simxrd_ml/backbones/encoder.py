"""Wrapper around the upstream ``XRDTransformerEncoder`` exposing tokens, intermediate layers and pooled
embeddings without changing the original computation.

Architecture dimensions are derived from the checkpoint tensors (input length from ``lin_xrd.weight``,
window width from the tokenizer MLP, number of windows from the fixed positional table, stride from
those three, depth from block indices, active bispectrum indices from the structured-head buffers).
``n_head`` is not recoverable from weights and is read from the released ``model_config.yaml``.

Upstream forward path for dense, composition-free input (``c=None``):

    x(B,1,L) -> channel 0 -> overlapping windows (B,W,win) -> local MLP -> + fixed sinusoidal PE
             -> 4-head self-attention (nn.MultiheadAttention) -> LayerNorm(residual)       ["tokenizer"]
             -> 12 x TransformerBlock (pre-LN self-attention + MLP)                        ["block1".."block12"]
             -> learned output token cross-attends to tokens (pool_cross_block) -> LayerNorm ["pooled"]
             -> bias-free linear head (structured scatter for bispectrum)                  ["head"]

Inactive in that path (never optimized here): ``lin_xrd``, ``cross_attn_blocks``, ``comp_embedding``.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Sequence
from dataclasses import asdict, dataclass

import torch
from torch import nn
from torch.utils.checkpoint import checkpoint as grad_checkpoint

from simxrd_ml.backbones.checkpoints import CheckpointBundle
from simxrd_ml.backbones.upstream import load_upstream_model_module
from simxrd_ml.preprocessing.grid import PRETRAINED_GRID

INACTIVE_PREFIXES = ("lin_xrd.", "cross_attn_blocks.", "comp_embedding.")


@dataclass
class ArchitectureSpec:
    input_dim: int = 8500
    window_size: int = 50
    stride: int = 25
    num_windows: int = 339
    d_model: int = 256
    h_dim: int = 512
    n_head: int = 8
    n_self_layer: int = 12
    n_cross_layer: int = 1
    ntokens: int = 119
    out_dim: tuple[int, int] = (10, 35)
    allowed_indices: list | None = None
    attn_pdrop: float = 0.2
    resid_pdrop: float = 0.2
    target: str = "bispec"

    def to_dict(self) -> dict:
        d = asdict(self)
        d["n_allowed"] = None if self.allowed_indices is None else len(self.allowed_indices)
        d.pop("allowed_indices")
        return d

    @classmethod
    def from_state_dict(cls, sd: dict[str, torch.Tensor], model_config: dict) -> ArchitectureSpec:
        input_dim = int(sd["lin_xrd.weight"].shape[1])
        window = int(sd["tokenizer.local_processor.0.weight"].shape[1])
        num_windows = int(sd["tokenizer.pos_encoding"].shape[0])
        if num_windows < 2 or (input_dim - window) % (num_windows - 1) != 0:
            raise ValueError("Cannot derive an integer tokenizer stride from checkpoint shapes")
        stride = (input_dim - window) // (num_windows - 1)
        d_model = int(sd["ln.weight"].shape[0])
        n_self = 1 + max(int(m.group(1)) for k in sd if (m := re.match(r"self_attn_blocks\.(\d+)\.", k)))
        cross = [int(m.group(1)) for k in sd if (m := re.match(r"cross_attn_blocks\.(\d+)\.", k))]
        h_dim = int(sd["self_attn_blocks.0.mlp.2.weight"].shape[0])
        out_dim = tuple(int(v) for v in model_config.get("out_dim", (10, 35)))
        allowed = None
        target = "direct" if model_config.get("type") == "transformerdirect" else "bispec"
        if "head.row_idx" in sd:
            allowed = torch.stack([sd["head.row_idx"], sd["head.col_idx"]], 1).tolist()
        cfg_d = model_config.get("d_model")
        if cfg_d is not None and int(cfg_d) != d_model:
            raise ValueError(f"model_config d_model={cfg_d} disagrees with checkpoint ({d_model})")
        if "n_head" not in model_config:
            raise ValueError("model_config lacks n_head (not derivable from weights)")
        return cls(
            input_dim=input_dim,
            window_size=window,
            stride=stride,
            num_windows=num_windows,
            d_model=d_model,
            h_dim=h_dim,
            n_head=int(model_config["n_head"]),
            n_self_layer=n_self,
            n_cross_layer=(max(cross) + 1) if cross else 0,
            ntokens=int(sd["comp_embedding.weight"].shape[0]),
            out_dim=out_dim,  # type: ignore[arg-type]
            allowed_indices=allowed,
            attn_pdrop=float(model_config.get("attn_pdrop", 0.0)),
            resid_pdrop=float(model_config.get("resid_pdrop", 0.0)),
            target=target,
        )


def build_upstream_model(spec: ArchitectureSpec) -> nn.Module:
    m = load_upstream_model_module()
    return m.XRDTransformerEncoder(
        input_dim=spec.input_dim,
        out_dim=tuple(spec.out_dim),
        d_model=spec.d_model,
        h_dim=spec.h_dim,
        n_head=spec.n_head,
        n_self_layer=spec.n_self_layer,
        n_cross_layer=spec.n_cross_layer,
        window_size=spec.window_size,
        stride=spec.stride,
        ntokens=spec.ntokens,
        attn_pdrop=spec.attn_pdrop,
        resid_pdrop=spec.resid_pdrop,
        transformer_proc="tokenization",
        input_type="dense",
        allowed_indices=spec.allowed_indices,
    )


TRAINABILITY_PRESETS = {
    # name: (tokenizer, number of last transformer blocks (-1 = all), pool+ln)
    "frozen": (False, 0, False),
    "pool": (False, 0, True),
    "last2": (False, 2, True),
    "last4": (False, 4, True),
    "full": (True, -1, True),
}


class PretrainedXRDEncoder(nn.Module):
    """Feature extractor around an upstream model instance.

    Args:
        upstream: an ``XRDTransformerEncoder``.
        spec: its architecture spec.
        init: 'pretrained' or 'random' (provenance only).
        variant: checkpoint variant name or None.
    """

    def __init__(self, upstream: nn.Module, spec: ArchitectureSpec, init: str, variant: str | None):
        super().__init__()
        self.model = upstream
        self.spec = spec
        self.init = init
        self.variant = variant
        self.grad_checkpointing = False
        self._frozen = False
        self.set_trainability("frozen")

    # ------------------------------------------------------------------ construction
    @classmethod
    def from_bundle(cls, bundle: CheckpointBundle, init: str = "pretrained", seed: int = 0) -> PretrainedXRDEncoder:
        sd = bundle.load_state_dict()
        spec = ArchitectureSpec.from_state_dict(sd, bundle.model_config)
        if spec.input_dim != PRETRAINED_GRID.n:
            raise ValueError(f"Checkpoint input_dim {spec.input_dim} != pretrained grid {PRETRAINED_GRID.n}")
        if init == "pretrained":
            model = build_upstream_model(spec)
            missing, unexpected = model.load_state_dict(sd, strict=True)  # raises on any mismatch
            assert not missing and not unexpected
        elif init == "random":
            with torch.random.fork_rng():
                torch.manual_seed(seed)
                model = build_upstream_model(spec)
        else:
            raise ValueError(f"init must be 'pretrained' or 'random', got {init}")
        return cls(model, spec, init, bundle.name)

    @classmethod
    def random(cls, spec: ArchitectureSpec | None = None, seed: int = 0) -> PretrainedXRDEncoder:
        spec = spec or ArchitectureSpec()
        with torch.random.fork_rng():
            torch.manual_seed(seed)
            model = build_upstream_model(spec)
        return cls(model, spec, "random", None)

    # ------------------------------------------------------------------ properties
    @property
    def d_model(self) -> int:
        return self.spec.d_model

    @property
    def num_tokens(self) -> int:
        return self.spec.num_windows

    @property
    def layer_names(self) -> list[str]:
        return ["local", "tokenizer"] + [f"block{i + 1}" for i in range(self.spec.n_self_layer)] + ["pooled", "head"]

    def token_centers_bins(self) -> torch.Tensor:
        """Index (on the pretrained grid) of each window's centre, for angular bookkeeping."""
        s, w = self.spec.stride, self.spec.window_size
        return torch.arange(self.spec.num_windows) * s + (w - 1) / 2.0

    # ------------------------------------------------------------------ trainability
    def set_trainability(self, preset: str = "frozen", tokenizer: bool | None = None, pool: bool | None = None,
                         last_blocks: int | None = None, head: bool = False) -> None:
        if preset not in TRAINABILITY_PRESETS:
            raise KeyError(f"Unknown trainability preset {preset}; options {sorted(TRAINABILITY_PRESETS)}")
        tok, nlast, pl = TRAINABILITY_PRESETS[preset]
        tok = tok if tokenizer is None else tokenizer
        pl = pl if pool is None else pool
        nlast = nlast if last_blocks is None else last_blocks
        nblocks = self.spec.n_self_layer
        nlast = nblocks if nlast < 0 else min(nlast, nblocks)
        for p in self.model.parameters():
            p.requires_grad_(False)
        m = self.model
        if tok:
            for name, p in m.tokenizer.named_parameters():
                if name != "pos_encoding":  # fixed sinusoidal encoding stays fixed
                    p.requires_grad_(True)
        for blk in list(m.self_attn_blocks)[nblocks - nlast:]:
            for p in blk.parameters():
                p.requires_grad_(True)
        if pl:
            for mod in (m.pool_cross_block, m.ln):
                for p in mod.parameters():
                    p.requires_grad_(True)
            m.output_token.requires_grad_(True)
        if head:
            for p in m.head.parameters():
                p.requires_grad_(True)
        # Inactive modules are never trainable.
        for name, p in m.named_parameters():
            if name.startswith(INACTIVE_PREFIXES):
                p.requires_grad_(False)
        self._frozen = not any(p.requires_grad for p in self.model.parameters())
        self.trainability = {"preset": preset, "tokenizer": tok, "last_blocks": nlast, "pool": pl, "head": head}
        if self._frozen:
            self.model.eval()

    @property
    def frozen(self) -> bool:
        return self._frozen

    def train(self, mode: bool = True) -> PretrainedXRDEncoder:
        super().train(mode)
        if self._frozen:
            self.model.eval()  # frozen encoder always deterministic (dropout off)
        return self

    def parameter_groups(self) -> dict[str, list[nn.Parameter]]:
        """Trainable parameters grouped as tokenizer / transformer / pool / head."""
        m = self.model
        groups: dict[str, list[nn.Parameter]] = {"tokenizer": [], "transformer": [], "pool": [], "head": []}
        for name, p in m.named_parameters():
            if not p.requires_grad:
                continue
            if name.startswith("tokenizer."):
                groups["tokenizer"].append(p)
            elif name.startswith("self_attn_blocks."):
                groups["transformer"].append(p)
            elif name.startswith(("pool_cross_block.", "ln.", "output_token")):
                groups["pool"].append(p)
            elif name.startswith("head."):
                groups["head"].append(p)
            else:  # pragma: no cover - defensive
                raise RuntimeError(f"Unexpected trainable parameter {name}")
        return groups

    def set_dropout(self, p: float | None) -> None:
        """Override all dropout probabilities in the encoder (None keeps upstream values)."""
        if p is None:
            return
        for mod in self.model.modules():
            if isinstance(mod, nn.Dropout):
                mod.p = p
            if isinstance(mod, nn.MultiheadAttention):
                mod.dropout = p

    # ------------------------------------------------------------------ forward
    def local_tokens(self, x: torch.Tensor) -> torch.Tensor:
        """Original windowing + local MLP on a pretrained-grid input (no positional encoding)."""
        tok = self.model.tokenizer
        if x.dim() == 3:
            x = x[:, 0, :]  # upstream: x.transpose(1, 2)[:, :, 0] -> channel 0 only
        if x.shape[-1] != self.spec.input_dim:
            raise ValueError(f"Encoder expects {self.spec.input_dim} bins, got {x.shape[-1]}")
        windows = x.unfold(-1, self.spec.window_size, self.spec.stride)  # == upstream python loop
        return tok.local_processor(windows)

    def tokenizer_attention(self, local_pe: torch.Tensor, token_mask: torch.Tensor | None = None) -> torch.Tensor:
        """Tokenizer 4-head self-attention + residual LayerNorm on position-encoded local tokens."""
        tok = self.model.tokenizer
        glob, _ = tok.global_processor(local_pe, local_pe, local_pe, key_padding_mask=token_mask)
        return tok.layer_norm(local_pe + glob)

    def tokenize(self, x: torch.Tensor, token_mask: torch.Tensor | None = None) -> dict[str, torch.Tensor]:
        local = self.local_tokens(x)
        local_pe = local + self.model.tokenizer.pos_encoding.unsqueeze(0)
        return {"local": local, "tokenizer": self.tokenizer_attention(local_pe, token_mask)}

    def forward_features(
        self,
        x: torch.Tensor,
        layers: Iterable[str] = ("pooled",),
        token_mask: torch.Tensor | None = None,
        stop_early: bool = True,
        local: torch.Tensor | None = None,
        local_pe: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """Return requested representations.

        x: (B, 1, L) or (B, L) preprocessed (z-scored) input on the pretrained grid.
        token_mask: optional (B, W) bool, True = ignore this token as attention key (e.g. windows with no
            observed data). Default None reproduces the upstream forward exactly.
        layers: subset of ``layer_names``; tokens are (B, W, D), pooled (B, D), head (B, 10, 35)/(B, 6)
            and 'head_active' (B, n_allowed) for the structured bispectrum head.
        """
        layers = set(layers)
        unknown = layers - set(self.layer_names) - {"head_active", "tokens"}
        if unknown:
            raise KeyError(f"Unknown layers {unknown}")
        if "tokens" in layers:
            layers.discard("tokens")
            layers.add(f"block{self.spec.n_self_layer}")
        need_pool = bool(layers & {"pooled", "head", "head_active"})
        block_ids = [int(n[5:]) for n in layers if n.startswith("block")]
        last_needed = self.spec.n_self_layer if (need_pool or not stop_early) else max(block_ids, default=0)
        out: dict[str, torch.Tensor] = {}
        if local_pe is None:
            if local is None:
                local = self.local_tokens(x)
            if local.shape[1] != self.spec.num_windows:
                raise ValueError("local tokens without PE must cover all windows; pass local_pe instead")
            local_pe = local + self.model.tokenizer.pos_encoding.unsqueeze(0)
        if "local" in layers:
            out["local"] = local if local is not None else local_pe
        h = self.tokenizer_attention(local_pe, token_mask)
        if "tokenizer" in layers:
            out["tokenizer"] = h
        for i, blk in enumerate(self.model.self_attn_blocks):
            if i >= last_needed:
                break
            if self.grad_checkpointing and self.training and torch.is_grad_enabled():
                h = grad_checkpoint(blk, h, None, token_mask, use_reentrant=False)
            else:
                h = blk(h, mask=token_mask)
            if f"block{i + 1}" in layers:
                out[f"block{i + 1}"] = h
        if need_pool:
            pooled = self.pool(h, token_mask)
            if "pooled" in layers:
                out["pooled"] = pooled
            if "head" in layers:
                out["head"] = self.model.head(pooled)
            if "head_active" in layers:
                head = self.model.head
                out["head_active"] = head.linear(pooled) if hasattr(head, "linear") else head(pooled)
        return out

    def pool(self, tokens: torch.Tensor, token_mask: torch.Tensor | None = None) -> torch.Tensor:
        m = self.model
        out_tok = m.output_token.repeat(tokens.shape[0], 1, 1)
        agg = m.pool_cross_block(out_tok, tokens, mask=token_mask)
        return m.ln(agg).squeeze(1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.forward_features(x, ("pooled",))["pooled"]

    def upstream_forward(self, x: torch.Tensor) -> torch.Tensor:
        """The unmodified upstream forward (for equivalence testing)."""
        return self.model(x)


def active_parameter_report(encoder: PretrainedXRDEncoder, layers: Sequence[str] = ("head",)) -> dict:
    """Which parameters receive gradient in the dense composition-free forward path."""
    enc = encoder
    saved = {n: p.requires_grad for n, p in enc.model.named_parameters()}
    for p in enc.model.parameters():
        p.requires_grad_(True)
    enc.model.zero_grad(set_to_none=True)
    was_training = enc.model.training
    enc.model.eval()
    x = torch.randn(2, 1, enc.spec.input_dim)
    out = enc.forward_features(x, layers)
    sum(v.float().pow(2).sum() for v in out.values()).backward()
    active, inactive = [], []
    for n, p in enc.model.named_parameters():
        (active if (p.grad is not None and p.grad.abs().sum() > 0) else inactive).append(n)
    n_active = sum(p.numel() for n, p in enc.model.named_parameters() if n in set(active))
    n_total = sum(p.numel() for p in enc.model.parameters())
    for n, p in enc.model.named_parameters():
        p.requires_grad_(saved[n])
        p.grad = None
    enc.model.train(was_training)
    if enc.frozen:
        enc.model.eval()
    inactive_tensors = {n: tuple(p.shape) for n, p in enc.model.named_parameters() if n in set(inactive)}
    return {"n_total": n_total, "n_active": n_active, "n_inactive": n_total - n_active, "inactive": inactive_tensors}
