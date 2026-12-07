# Preliminary results (CPU smoke studies, **synthetic data only**)

> **Provenance.** Every number on this page comes from files under `outputs/` produced by the scripts in
> this repository on 2026-12-07, in a 4-vCPU cloud container **without a GPU**. All model results use the
> **synthetic** development dataset `data/grid_study/r10-80_s0.02` (provenance `synthetic_dev`), **one
> seed**, the **validation split only**. **These are not Production DB results.** No model was trained or
> evaluated on Production DB v1 or v2, and the test split was never evaluated (see `PROGRESS.md`).
> Numbers are for checking that the pipeline works and for forming hypotheses to test on Production DB v1.
> They are not claims about performance on Production data.

Regenerate everything below:

```bash
python scripts/inspect_checkpoint.py --variants all
python scripts/validate_dataset.py --metadata-only references/production_db_v1_metadata
python scripts/run_experiments.py --matrix configs/experiments/matrix_cpu_smoke.yaml
python scripts/analyze_layers.py --data data/grid_study/r10-80_s0.02 --out outputs/smoke/layerwise --max-pairs 300
python scripts/summarize_results.py --root outputs/smoke --reference baselines/ridge_physics arch_D1_block9_frozen
```

## 1. Setup

* **Data.** Synthetic four-grid study, production-like grid: 10–79.98° at 0.02° (3500 points), 1.54184 Å.
  It has 40 structures (24/8/8 train/val/test by structure) with 41 patterns each: one exact
  zero-strain pattern and 40 strained ones (≤ 1 % RMS, half below 0.2 %). There is no noise and no
  background (`LIMITATIONS.md`). Validation has **328 samples from 8 structures**.
* **Backbone.** `mpfull_aug_bispec` (the default), frozen unless stated, with grid adapter G-B unless
  stated.
* **Training.** `configs/experiments/smoke_cpu.yaml` plus the matrix's common overrides: up to 30 epochs,
  early stopping on val MAE with patience 8, AdamW, lr 1e-3 for new modules, batch 16, MSE in model space.
  The G-D adapter runs cannot use the feature cache and are limited to 4 epochs.
* **Statistics.** 95 % CIs come from a structure-level (cluster) bootstrap with 500 resamples over the 8
  validation structures. Paired differences resample the same structures for both runs. With only 8
  clusters, the CIs are wide and approximate.

## 2. Pretrained checkpoints (independent verification)

`outputs/checkpoint_reports/<variant>.json`. For each variant, the wrapped encoder's forward pass was
compared with the pinned upstream `training/model.py` on identical inputs.

| variant | epoch | max abs diff vs upstream | bit-exact | active head coefficients |
|---|---:|---:|:---:|---:|
| mpfull_aug_bispec (default) | 42 | 0.0 | yes | 180 |
| mpfull_cag_bispec | 344 | 0.0 | yes | 180 |
| mp20_aug_bispec | 113 | 0.0 | yes | 131 |
| mp20_cag_bispec | 635 | 0.0 | yes | 131 |
| mpfull_aug_direct | 12 | 0.0 | yes | n/a |
| mpfull_cag_direct | 65 | 0.0 | yes | n/a |
| mp20_aug_direct | 12 | 0.0 | yes | n/a |
| mp20_cag_direct | 103 | 0.0 | yes | n/a |

## 3. Pretraining overlap of Production DB v1 (real metadata, no arrays)

`outputs/validation/production_db_v1_metadata.json`, from `references/production_db_v1_metadata/structures.csv`
and the upstream split lists. Rows are Production DB v1 splits; columns are the upstream MP-full split
each structure belongs to.

| v1 split | in mpfull train | in mpfull val | in mpfull test |
|---|---:|---:|---:|
| train | 473 | 176 | 151 |
| val | 64 | 24 | 12 |
| test | **60** | 27 | 13 |

All 1000 structures appear in MP-full. **60 of the 100 v1 test structures** were in the training set of
the default checkpoint (15 of 100 for `mp20_*`). The checkpoint was trained on ideal patterns and lattice
targets, not on strain, so this is not label leakage. It is, however, a familiarity confound for any
claim of transfer, so test results must be stratified by membership (`EXPERIMENT_PROTOCOL.md` §5).

## 4. Label-free physical baselines (validation)

`outputs/smoke/baselines/`. These baselines use no neural network. Only `*_calibrated` and `ridge_physics`
fit anything on train; alpha is selected on validation MAE.

| baseline | val MAE | 95 % CI | R² |
|---|---:|---|---:|
| ridge_physics (23 features) | **0.000380** | [0.000335, 0.000420] | 0.964 |
| peak_eps_rms | 0.000753 | [0.000608, 0.000874] | 0.784 |
| bragg_fit_abs | 0.001067 | [0.000937, 0.001186] | 0.606 |
| global_abs_eps | 0.001151 | [0.000981, 0.001367] | 0.567 |
| global_abs_eps_calibrated | 0.001246 | [0.001151, 0.001340] | 0.712 |
| train_median | 0.002497 | [0.002347, 0.002729] | −0.207 |
| train_mean | 0.002642 | [0.002546, 0.002767] | 0.000 |

The physical baselines predict exactly 0 on the exact zero-strain patterns. This is a property of clean
synthetic data and should not be expected on Production data.

## 5. Pooled readout: model A for each grid method (validation)

`outputs/smoke/grid_*`. Same head and same budget; frozen encoder, except G-D, whose folded native
first layer is trained (4 epochs).

| run | grid method | val MAE | 95 % CI | R² |
|---|---|---:|---|---:|
| grid_GA_A_frozen | G-A full-grid fill | 0.002417 | [0.002308, 0.002543] | −0.083 |
| grid_GC_A_frozen | G-C coverage mask (0.5) | 0.002516 | [0.002331, 0.002770] | −0.141 |
| grid_GB_A_frozen | G-B observed-range tokens | 0.002540 | [0.002260, 0.002896] | −0.271 |
| grid_GD0_A_frozen | G-D0 naive (negative control) | 0.002642 | [0.002480, 0.002839] | −0.290 |
| grid_GD_A_adapter | G-D folded adapter, trained | 0.002660 | [0.002359, 0.003029] | −0.348 |
| grid_GDno_A_adapter | G-D non-overlapping, trained | 0.002614 | [0.002303, 0.002954] | −0.316 |
| grid_GD_A_random_adapter | G-D, random-init native layer, trained | 0.002267 | [0.002010, 0.002528] | 0.121 |

**With any grid method, model A is at best marginally better than predicting the training mean
(0.002642): the best R² is 0.12.** The grid methods therefore cannot be ranked with a pooled readout. The bottleneck
is the pooled embedding, not the grid (§7).

## 6. Paired architectures (validation; G-B and a frozen encoder wherever an encoder is used)

`outputs/smoke/arch_*`, `init_*`. "Block 12" is each model's default token layer (the last block).

| run | readout | val MAE | 95 % CI | R² | Δ vs ridge_physics [95 % CI] |
|---|---|---:|---|---:|---|
| arch_F_hybrid | F, physics features + pooled branch | **0.000479** | [0.000382, 0.000636] | 0.953 | +0.000099 [+0.000013, +0.000220] |
| arch_D1_block9_frozen | D1 tokens, block 9 | **0.000482** | [0.000420, 0.000541] | 0.947 | +0.000102 [+0.000010, +0.000172] |
| arch_E_frozen | E, several depths | 0.000543 | [0.000411, 0.000737] | 0.930 | +0.000163 [+0.000044, +0.000318] |
| arch_D1_frozen | D1 tokens, block 12 | 0.000628 | [0.000519, 0.000761] | 0.917 | +0.000248 [+0.000097, +0.000386] |
| arch_G_rawwindow | G, raw windows, **no pretrained encoder** | 0.000632 | [0.000453, 0.000840] | 0.899 | +0.000252 [+0.000065, +0.000454] |
| init_GB_D1_random | D1, **random-init** encoder, block 12 | 0.000766 | [0.000636, 0.000876] | 0.862 | +0.000386 [+0.000283, +0.000488] |
| arch_D2_block9_frozen | D2 banded cross-attn, block 9 | 0.000775 | [0.000591, 0.000985] | 0.874 | +0.000395 [+0.000204, +0.000583] |
| arch_D2_frozen | D2, block 12 | 0.001135 | [0.001023, 0.001251] | 0.723 | +0.000755 [+0.000628, +0.000866] |
| arch_A_diffonly_frozen | A, pooled, ops `[diff, absdiff]` | 0.001622 | [0.001309, 0.001998] | 0.494 | +0.001242 [+0.000865, +0.001628] |
| arch_C_frozen | C, bispectrum coefficients | 0.002400 | [0.002199, 0.002600] | 0.075 | +0.002020 [+0.001833, +0.002197] |
| grid_GB_A_frozen | A, pooled, default ops | 0.002540 | [0.002260, 0.002896] | −0.271 | +0.002160 [+0.001874, +0.002462] |
| init_GB_A_random | A, pooled, **random-init** encoder | 0.002539 | [0.002395, 0.002714] | −0.038 | +0.002159 [+0.001986, +0.002372] |

Paired differences against `arch_D1_block9_frozen` are in `outputs/smoke/summary/paired_vs_arch_D1_block9_frozen.csv`:

* D1 at block 9 beats D1 at block 12 by 0.000146 [0.000032, 0.000281], D2 at block 9, the random-init D1,
  and every pooled model.
* Its differences from E (+0.000061 [−0.000056, +0.000238]), from F (−0.000003 [−0.000109, +0.000147])
  and from the raw-window model G (+0.000150 [−0.000035, +0.000353]) are inconclusive.
* ridge_physics is better than D1 at block 9 by 0.000102 [0.000010, 0.000172], and better than F by
  0.000099 [0.000013, 0.000220]. **No learned model beats the best label-free physical baseline on this
  clean synthetic set.**

## 7. Token readout for each grid method (validation, D1 at block 9, frozen)

`outputs/smoke/gridtok_*`. This repeats the grid comparison with the readout that works.

| run | grid method | tokens | val MAE | 95 % CI | R² | Δ vs G-B [95 % CI] |
|---|---|---:|---:|---|---:|---|
| gridtok_GD0_D1 | G-D0 naive (1.0° windows; negative control) | 139 | 0.000479 | [0.000406, 0.000558] | 0.947 | −0.000003 [−0.000081, +0.000085] |
| arch_D1_block9_frozen | G-B | 278 | 0.000482 | [0.000420, 0.000541] | 0.947 | (reference) |
| gridtok_GC_D1 | G-C (min coverage 0.5) | 280 valid of 339 | 0.000484 | [0.000420, 0.000537] | 0.948 | +0.000002 [−0.000019, +0.000025] |
| gridtok_GDno_D1 | G-D non-overlapping native windows | 139 | 0.000494 | [0.000461, 0.000535] | 0.945 | +0.000012 [−0.000028, +0.000057] |
| gridtok_GA_D1 | G-A full-grid fill | 339 | 0.000499 | [0.000434, 0.000558] | 0.943 | +0.000017 [−0.000019, +0.000058] |
| gridtok_GB_D1_random | G-B, **random-init** encoder | 278 | 0.000777 | [0.000646, 0.000911] | 0.848 | +0.000295 [+0.000157, +0.000433] |

**All differences between grid methods are inconclusive.** The G-D0 negative control, whose physical
receptive field is twice what the tokenizer was pretrained on, is *not* worse on this data. Section 8
finds the same with linear probes. Plausible reasons: the synthetic peaks are noise-free and fairly broad
(Caglioti plus 10 nm Scherrer), and a trained readout can absorb a uniform 2× rescaling of the tokenizer's
input. This must be retested on Production DB v1 before any grid method is preferred on accuracy. G-D
non-overlapping uses half the tokens (2.9 vs 6.4 GFLOP per pattern) at no measurable loss here, which
makes it the main candidate for v2 scale.

## 8. Layer-wise analysis (validation linear probes, 300 pairs per split)

`outputs/smoke/layerwise/summary.csv`. For token layers, ridge on `[mean|t1−t0|, mean(t1−t0)]` per
channel, averaged over valid tokens; for pooled, on `[|z1−z0|, z1−z0]`. `raw` applies the same to the
z-scored samples of the same physical windows. Alpha is chosen on
validation.

| layer | pretrained G-B | pretrained G-A | pretrained G-D0 | random G-B |
|---|---:|---:|---:|---:|
| raw windows | 0.001217 (0.71) | 0.001223 (0.70) | n/a | 0.001217 (0.71) |
| local MLP | 0.001009 (0.75) | 0.001035 (0.73) | 0.000931 (0.77) | 0.001013 (0.75) |
| tokenizer | 0.000764 (0.86) | 0.000764 (0.86) | 0.000729 (0.87) | 0.000936 (0.75) |
| block 3 | 0.000507 (0.94) | 0.000557 (0.93) | 0.000458 (0.94) | 0.000978 (0.72) |
| block 5 | 0.000483 (0.95) | 0.000591 (0.91) | 0.000462 (0.95) | 0.000993 (0.74) |
| block 7 | 0.000514 (0.93) | 0.000581 (0.92) | **0.000441 (0.96)** | 0.000945 (0.75) |
| block 9 | **0.000479 (0.94)** | 0.000544 (0.93) | 0.000480 (0.95) | 0.000951 (0.78) |
| block 10 | 0.000510 (0.93) | **0.000496 (0.94)** | 0.000473 (0.94) | 0.000950 (0.78) |
| block 12 | 0.000703 (0.89) | 0.000655 (0.90) | 0.000825 (0.75) | 0.000939 (0.79) |
| pooled | 0.001910 (0.18) | 0.002368 (−0.60) | 0.001733 (0.39) | 0.001063 (0.71) |

Each cell gives val MAE, with R² in parentheses. Probes on the full grid of layers are in the CSV.

Two more adapters (`outputs/smoke/layerwise_extra/summary.csv`, same protocol):

| layer | pretrained G-C (min coverage 0.5) | pretrained G-D non-overlap (139 tokens) |
|---|---:|---:|
| tokenizer | 0.000763 (0.86) | 0.000764 (0.86) |
| block 3 | 0.000511 (0.94) | 0.000560 (0.92) |
| block 5 | 0.000487 (0.95) | **0.000517 (0.94)** |
| block 9 | **0.000481 (0.94)** | 0.000552 (0.92) |
| block 12 | 0.000700 (0.89) | 0.000692 (0.88) |
| pooled | 0.001857 (0.27) | 0.001935 (0.15) |

With half the tokens, G-D non-overlap peaks earlier (block 5) and slightly lower than G-B, but the trained
D1 readout on it (§7) is indistinguishable from G-B.

Sensitivity metrics from the same file:

* The relative L2 change between reference and perturbed features grows with depth for the pretrained
  encoder: 0.068 at the tokenizer, 0.111 at block 9, 0.173 at block 12. For the random encoder it is
  about 0.019 at every depth.
* The Spearman correlation between that change and the target is 0.92 for raw windows, and 0.97 at
  blocks 7–11 for the pretrained encoder.
* `tok_peak_rho`, the Spearman correlation across tokens between a token's change and the peak content
  of its window, falls with depth from 0.81 (raw) to 0.33 (block 9) and 0.20 (block 12). Deeper tokens
  carry changes away from the windows that contain the peaks.
* The zero-strain floor is exactly 0 at every layer, because the reference and zero-strain patterns are
  identical and the encoder is deterministic.

## 9. CPU throughput (contended; **not** a GPU or DGX measurement)

`outputs/profile/profile_cpu_20261207_092103.csv`: fp32, batch 8, measured while other smoke jobs were
running on the same 4 vCPUs. The numbers are only meaningful relative to each other.

| grid method | mode | tokens | patterns/s | peak memory (MB) |
|---|---|---:|---:|---:|
| G-B | encode | 278 | 3.3 | 924 |
| G-D non-overlap | encode | 139 | 26.7 | 924 |
| G-D non-overlap | train adapter | 139 | 17.2 | 1403 |

The 8× gap is larger than the 2.2× FLOP ratio, which is expected on a contended CPU. **It says nothing
about GB10 throughput**, which `scripts/profile.py` must measure on the DGX (`DGX_SETUP.md`).

## 10. Interpretation (hypotheses for Production DB v1)

1. **Pooled bottleneck.** The pretrained pooled embedding, and the bispectrum head that is a linear map of
   it, carries little linearly decodable strain information: probe R² is 0.18 for G-B and −0.60 for G-A,
   and models A and C are no better than the mean. A random-init encoder's pooled features score better
   (0.71) because they stay close to the input. The likely explanation is that the pretrained model
   learned lattice invariants at about 6 % MAPE, and pooling discards sub-percent peak shifts. This is
   consistent with the paper's accuracy, but it is not proven.
2. **Token readout works. Pretraining helps relative to a random encoder; against a small trained
   raw-window model the evidence is weak.** Mid-depth tokens (blocks 3–10) reach R² 0.93–0.96 in linear
   probes, compared with about 0.75 for random-init tokens and 0.71 for raw windows. The trained
   D1 readout at block 9 reaches val MAE 0.000482 (R² 0.947), compared with 0.000777 (R² 0.848) for the
   same model and layer on a random-init encoder (paired difference +0.000295 [+0.000157, +0.000433]).
   However, model G, which trains a small network on the raw windows with no pretrained encoder, reaches
   0.000632. Its difference from D1 at block 9 (+0.000150 [−0.000035, +0.000353]) is not resolved with 8
   validation structures. Whether pretraining is worth its cost is therefore an open question for
   Production DB v1, which has 33× more training structures (800 vs 24). The G2 group (pretrained vs
   random encoder vs model G) and G4 (fine-tuning depth) answer it.
3. **Structure-identity shortcut.** Model A with only difference features `[z1−z0, |z1−z0|]` (0.001622)
   beats model A with the default `[z0, z1, z1−z0, z0·z1]` (0.002540). With 24 training structures,
   absolute embeddings let the head memorise structures rather than strain. Production DB v1 has 800
   training structures, so the effect may shrink there; keep the diff-only ablation in the matrix.
4. **Physics is a strong baseline on clean data.** Ridge on 23 label-free Bragg and peak features is the
   best method here. The advantage of the learned models should be judged on Production data, where noise,
   peak overlap and profile differences are expected to hurt peak matching more than learned features.
   F, which combines the physics features with a pooled backbone branch, reaches 0.000479. This is the
   best learned model, level with D1 at block 9, but still behind ridge (+0.000099 [+0.000013, +0.000220]).
   An F variant on block-9 tokens instead of the pooled branch is the natural next step.
5. **Grid method.** No difference is detectable at this scale, and the negative control is not worse. The
   default stays G-B for exactness, pending the GRID group on v1 with 3 seeds (`PROGRESS.md`, decisions).

## 11. What these results do not show

* Anything about Production DB v1/v2 accuracy, or about how the collaborator's Model C compares (its
  checkpoint is verified but has not been run on Production data; its reported numbers come from a
  different dataset and are not comparable to these synthetic validation numbers).
* Fine-tuning of encoder blocks. Only frozen encoders and the G-D adapter were trained on CPU; the
  `last4`/`full` presets are tested for correctness, not for accuracy.
* Seed variance. There is one seed; the production matrix uses three.
* Any GPU, bf16 or DGX behaviour.
