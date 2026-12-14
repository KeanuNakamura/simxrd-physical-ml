# Architectures

Two independent design axes:

1. **Grid adaptation** (§2): how a pattern on the production grid (10–79.98°, 0.02°, 3500 points) becomes
   input to a transformer pretrained on 5–89.99°, 0.01°, 8500 points.
2. **Paired comparison** (§3): how the ideal and perturbed representations are combined to predict
   physical targets.

Any grid adapter can be combined with any paired architecture that uses the backbone. Select both in YAML:

```yaml
model:
  name: D2                                   # A, B, C, D1, D2, D3, E, F, G, paired_cnn, collab_cnn
  backbone:
    variant: mpfull_aug_bispec
    init: pretrained                         # or random (identical architecture, upstream init, no weights)
    grid_adapter: {method: G-B}              # G-A, G-B, G-C, G-D, G-D0 (+ options below)
    trainability: {preset: frozen}           # frozen | pool | last2 | last4 | full
```

## 1. The pretrained backbone (verified, see `RESEARCH_BACKGROUND.md`)

Upstream `XRDTransformerEncoder`, pinned commit `54348893`, dense composition-free path:

```
x (B, 8500) z-scored, channel 0 only
 → windows: 339 tokens, window 50 bins (0.50°), stride 25 bins (0.25°)        [unfold]
 → local MLP 50→512→256 (GELU)
 → + fixed sinusoidal positional row k (nn.Parameter, requires_grad=False)
 → tokenizer: 4-head self-attention + residual LayerNorm
 → 12 × pre-LN transformer block (d=256, MLP 512, 8 heads, dropout 0.2)
 → learned output token cross-attends to all tokens → LayerNorm → pooled z (256)
 → bias-free structured linear head → bispectrum (10, 35) with 180 active coefficients (mp20: 131)
```

`lin_xrd`, `cross_attn_blocks` and `comp_embedding` are present in the state dict but **not used** in this
path (no gradient, 2.996 M of 13.80 M stored values). Our wrapper (`backbones/encoder.py`) reproduces the
upstream forward **bit-exactly** for all 8 released variants and exposes `local`, `tokenizer`,
`block1…block12`, `pooled`, `head`, `head_active`.

Trainability presets never unfreeze inactive modules or the fixed positional table. A fully frozen encoder is
kept in `eval()` mode, so dropout is off and features are deterministic and cacheable.

## 2. Grid adaptation (research problem; `backbones/grid_adapters.py`)

The key observation: everything after the local MLP is **length-agnostic**. Attention and pooling have no
sequence-length-dependent parameters, and the only position-dependent quantity is the fixed positional row
`k` of each token. A token is therefore a *physical* object: token k covers
2θ = 5° + 0.01°·(25k + j), j = 0…49, carrying positional row k. Any subset of tokens can be fed to the
transformer, provided each keeps its own row k. All adapters share this physical-token definition.

| | name | tokens (production grid) | what enters the model in unobserved regions | new params |
|---|---|---|---|---|
| **G-A** | full-grid interpolation + fill | 339 | fill value (default: zero intensity in max-normalized units → z = −μ/σ) | 0 |
| **G-B** | observed-range tokenization | 278 (k = 20…297; centres 10.245–79.495°) | nothing: tokens outside are dropped | 0 |
| **G-C** | coverage-aware masking | 339 kept, 278 (min_coverage=1) or 280 (0.5) valid | masked as attention keys in tokenizer attention, all 12 blocks and pooling; optional learned "missing" embedding | 0 / 256 |
| **G-D** | native 0.02° tokenizer | 278 (stride 0.25°) or 139 (`native_stride: nonoverlap`, 0.50°) | dropped | 27 136 (folded first layer) |
| **G-D0** | naive control | 139 | n/a | 0 |
| **G-E** | grid-independent sampler | any | any | 0 |

**G-A: full-grid interpolation and padding.** Linear interpolation onto 8500 bins, then max-normalization
over the *observed* bins, then the variant's z-score. The fill is applied in raw (max-normalized) space, so
"no data" looks exactly like "zero intensity", which is the documented weakness of this method. 1501 of 8500
bins (5–9.99° and 79.99–89.99°) are fill. Equivalent to the upstream forward on the filled pattern
(tested, max diff 4.6e-5 from float32 interpolation).

**G-B: observed-range tokenization.** Each pretrained window is sampled directly from the production grid
(0.01° positions are interpolated between 0.02° samples; even positions coincide with native samples).
Tokens whose 50 samples are not all inside 10–79.98° are dropped. The kept tokens keep their **original**
positional rows 20…297. Coordinates are not reset to start at 5°. No fill values enter the model, and the
physical window (0.50°) and stride (0.25°) are preserved exactly.

**G-C: coverage-aware masking.** Keeps all 339 tokens but passes a key-padding mask built from per-token
coverage (the fraction of window samples inside the observed range) to tokenizer attention, every block and
pooling. With `min_coverage: 1` its outputs on the kept tokens equal G-B (tested: 3.8e-4 on block12, 6e-6 on
pooled; the difference is the masked tokens' residual stream, which never reaches the valid tokens).
`min_coverage: 0.5` also admits the two partially covered edge windows. Their unobserved samples are filled
in z-space, and `missing_embedding: true` adds a learned vector scaled by (1 − coverage). That vector is
zero-initialised, so the model starts identical to the pretrained one, and it lets the model tell "missing"
apart from "zero intensity".

**G-D: native-resolution tokenizer.** On the 0.02° grid a 0.50° window holds 26 native samples. The
linear-interpolation operator from 26 native samples to the 50 pretrained sub-samples is an exact 50×26 matrix
`U_p`, with one of two phases p depending on whether the window starts on a native sample. Folding it into the
first local-MLP layer, `W' = W·U_p` (512×26 per phase), gives a native tokenizer that **reproduces G-B exactly
at initialization** without any resampling step (tested: 1.1e-3 on block12, 6.7e-6 on pooled). It adds
2 × 512 × 26 + 512 = 27 136 trainable parameters (`adapter_trainable: true`). Those parameters can then adapt
to the coarser sampling while the encoder stays frozen (adapter-only fine-tuning) or trains partially.
Options: `native_stride: nonoverlap` (0.50° stride: half the tokens, same physical window, each window
phase 0) and `native_init: random` (control: random first layer).

**G-D0: naive control, deliberately wrong.** The unmodified 50-sample tokenizer applied directly to
0.02° data: each window spans **1.0°** (twice the pretrained receptive field), the stride is 0.5°, and
positional rows no longer correspond to the angles they had in pretraining. It exists to measure how much
correct physical bookkeeping matters.

**G-E: grid-independent design.** `WindowSampler`, the mechanism behind G-A/B/C, already takes an
*arbitrary* source grid (any start/step/length, irregular sampling allowed by linear interpolation) plus
an optional wavelength mapping through d-spacing. It maps any grid onto the same physical tokens, so v1, v2,
the four synthetic grids and future experimental scans all reach one representation. Longer-term
extensions (`NEXT_STEPS.md`): continuous angle-aware positional encodings (sinusoid evaluated at the window's
2θ or Q), and a learned resolution-conditioned tokenizer trained on multi-grid renderings of the same
structures.

Practical notes:

* Interpolation never creates information. 0.01° samples between 0.02° production samples are linear
  interpolants. G-B and G-D see exactly the same information; G-D just learns on it directly.
* Normalization: max-normalization uses observed samples only (all adapters). The z-score is the
  checkpoint's (`xrd_norm_stats.json`, different for each variant). Under G-A the fill value is shifted by
  the z-score like any other zero.
* Fewer tokens do not automatically mean higher throughput; `scripts/profile.py` measures it.

## 3. Paired architectures (`models/`)

All models receive raw native-grid `ideal` and `perturbed` patterns and return `pred` (and `var` if
probabilistic). Ideal and perturbed patterns share the encoder, run as one concatenated batch.

| | name | comparison happens | trainable params (frozen backbone, defaults) | notes |
|---|---|---|---|---|
| **A** | `pooled_fusion` | after pooling: MLP on `[z0, z1, z1−z0, z0·z1]` (`ops` configurable) | 262 657 | cheapest; cacheable (1 KB/pattern) |
| **B** | `early_fusion` | at the tokenizer: one joint pass per pair | 91 649 + unfrozen encoder | `fusion: expand / projection / ref_diff`, all zero-initialised so the model starts as the pretrained one; requires G-A/B/C; not cacheable |
| **C** | `bispectrum` | on predicted bispectrum coefficients (cube-root or raw), `mode: only / aux` | 139 833 | the bispectrum head is a bias-free linear map of z, so it adds a physically meaningful basis but no information |
| **D1** | `token_fusion` | token-wise `[t0, t1, t1−t0, |t1−t0|, t0·t1]` → width-64 MLP → local conv → multi-head attention pooling over valid tokens | 128 835 | needs per-token features (cacheable, 285 KB/pattern fp32) |
| **D2** | `local_xattn` | perturbed tokens attend to reference tokens within ±r tokens (`radius: 2` = ±0.5°) | 108 803 | banded attention: O(T·(2r+1)) memory, never builds T×T scores; also outputs the expected attention offset (a learned "peak shift" proxy) |
| **D3** | `global_xattn` | dense cross-attention | 92 291 | O(T²) reference for D2 |
| **E** | `multilevel` | D1-style comparisons at several depths with softmax layer weights | 280 584 | reports the learned layer weights |
| **F** | `physics_hybrid` | label-free physics features (Bragg-warp scan, peak matching, …) ± a learned pooled branch | 167 426 (19 713 without backbone) | `use_backbone: false` gives a pure physics MLP |
| **G** | `raw_window` | same physical windows, raw intensities, small trained window MLP + convs | 81 219 | no pretraining: isolates the value of pretrained features |
| **H** | `peak_token` | one token per reference reflection: the measured pattern is resampled around each reflection (default in apparent-strain coordinates `2θ_k − 2e·tanθ_k`, `e ∈ ±strain_max`, `strain_points` samples), plus a blurred reference window and per-reflection scalars (intensity, tan θ, angle features) → token MLP → transformer over reflections (padding-masked) → attention pooling | 417 411 | no pretraining; reflections are the `max_peaks` strongest reference bins (`peak_source: topk`) or local maxima (`nms`, for broadened references); `coord: two_theta`, `use_ideal_window`, `use_scalars`, `attn_layers` are ablation switches |
| | `paired_cnn` | independent 2-channel 1D CNN with a difference channel | 164 993 | **not** the collaborator's Model C |
| | `collab_cnn` | the collaborator's **exact** Model A / Model C classes, imported unmodified from `references/model_c/` | 537 441 / 537 553 | strict checkpoint loading. Without the collaborator's checkpoint this is a freshly initialised network and its results are **not** Model C's |

G ablation switches (defaults reproduce the original model bit-for-bit): `inputs` (which of ideal / perturbed /
difference the window MLP sees), `norm`, `use_pos`, `pool`, `conv_layers` / `conv_kernel` / `conv_dilations`,
`attn_layers` / `attn_heads`, `ideal_blur_deg`, and `axis: log_sin` (resample both patterns onto a uniform ln sin θ
axis, where an isotropic strain is a translation).

Heads (`models/heads.py`): `OutputHead` gives softplus outputs for nonnegative targets and linear outputs
for signed ones. With `probabilistic: true` it adds a softplus variance (+ min_var) trained with Gaussian
NLL. Multi-target training uses per-target scales, masks and weights (`DATA_FORMAT.md` §4).

Token features are passed through a non-affine LayerNorm before comparison. Late-block token norms are
large, and without this softplus heads saturated in D1/E during development.

### Fine-tuning presets and parameter groups

`parameter_groups()` returns `new` (heads/fusion), `adapter` (G-D folded layer, G-C embedding), `tokenizer`,
`transformer`, `pool`, `head`. Each gets its own learning rate (defaults `new` 1e-3, `adapter` 1e-4,
pretrained groups 1e-5), with warmup + cosine decay, gradient clipping and accumulation. Presets: `frozen`
(cache possible), `pool` (pooling only), `last2` / `last4` (top blocks + pooling), `full` (everything that
is active). Optional dropout override and gradient checkpointing for full fine-tuning.

## Indexed-reflection variant of H (session 5)

`model.peak_source=reflections` replaces H's stick-pattern tokens by the reference crystal's reflections expanded to
symmetry members (one token per member, at most `data.reflections.max_reflections`, default 192). Each token gets
the same strain-coordinate windows as H plus the sensitivity ∂ε_hkl/∂(ln a, ln b, ln c, α, β, γ) of its plane spacing
to the cell parameters (`model.use_sensitivity`, default on), computed from the reference structure. This requires
`data.reflections.structures` (reference structures in the dataset's cell setting; see `docs/DATA_FORMAT.md`).
`model.readout=lsq` adds a Bragg least-squares readout: every token proposes a plane strain and a confidence, the
cell strains solve the weighted least-squares problem against the sensitivities, and the pooled head adds a
zero-initialised correction. The reference structure is a model input in this variant; the deformed lattice never is.
Results: `docs/PRODUCTION_V1_RESULTS.md` §5, `docs/V2_READINESS.md`.
