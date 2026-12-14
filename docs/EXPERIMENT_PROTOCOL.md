# Experiment protocol

## 1. Rules that every experiment follows

1. **Splits come from the data files** and are structure-level. They are never re-drawn. Training fractions
   (`data.train_structure_fraction`) subsample *train structures* only; val and test are fixed.
2. **Model selection, early stopping, hyperparameter and layer choice use the validation split only.**
   `scripts/train.py` never touches the test split unless `run.evaluate_test=true`.
   `scripts/evaluate.py --split test` refuses to run without `--confirm-test`. No matrix in `configs/` evaluates
   test.
3. **Test evaluation is confirmatory and happens once**, for a set of finalists fixed in advance (§6), after
   all validation-based decisions. Every test evaluation is listed in `PROGRESS.md` with its date.
4. **Uncertainty is structure-level.** Samples of one structure are correlated (30 per structure in v1), so
   every confidence interval is a cluster bootstrap over structures (`evaluation/metrics.py`). Model
   comparisons use the **paired** structure-bootstrap of the MAE difference on identical samples
   (`paired_difference_bootstrap`). A difference whose 95 % CI contains 0 is reported as inconclusive.
5. **Seeds**: main comparisons use 3 seeds (`seeds: [0, 1, 2]` in the production matrix). Report mean ±
   std over seeds next to the bootstrap CI, because the CI covers data variability only.
6. **Comparable budgets.** Within a comparison, runs share the head, optimizer, schedule, epochs and early
   stopping. Each table also reports trainable parameters, wall time, throughput and peak memory. When a
   method cannot use the feature cache (trainable adapter or encoder), its epoch budget is stated
   explicitly and compared at matched epochs via `history.csv`.
7. **Controls in every comparison**: train-mean predictor, physical baselines, random-init backbone of the
   identical architecture, raw-window model (G), and the naive grid control (G-D0) where grids are compared.
8. **Everything is reported in physical units** with provenance (dataset manifest, checkpoint SHA256,
   config hash, cache key) stored next to the predictions.

## 2. Metrics

`evaluate_predictions` reports, per target:

* MAE, RMSE, R², bias, median AE, prediction/true std, number of negative predictions;
* structure-macro MAE and per-structure MAE quantiles;
* breakdowns by crystal system, deformation mode and **strain_rms band**: `zero`, `very_low` (<0.1 %),
  `low` (0.1–0.2 %), `low_mid` (0.2–0.4 %), `medium`, `high`, `very_high` (≥0.8 %). The small-strain bands
  are the scientifically hardest and most relevant;
* exact-zero behaviour: mean prediction and fraction below 1e-4 for true zero strain;
* probabilistic heads: NLL, central-interval coverage at 50/80/90/95 %, interval width, and the Spearman
  correlation between |error| and predicted σ;
* Production DB: additionally **stratified by pretraining membership** of the structure (§5).

## 3. Grid-adaptation study (priority)

**Question.** How should a model pretrained on 5–89.99° at 0.01° consume 10–79.98° at 0.02° data (Production
DB v1 and v2) without regenerating the data?

**Design.** Methods G-A, G-B, G-C (min_coverage 0.5, ± missing embedding), G-D (folded, adapter-only
fine-tuning; non-overlapping stride; random-init control), G-D with last-4 fine-tuning, and G-D0 (naive)
are compared with:

* **the same structures, perturbations and splits** (same dataset, or the four-grid synthetic renderings);
* **the same readout**: D1 on block 9, chosen on validation by the layer-wise probe analysis, plus model A
  as a pooled-readout reference;
* the same optimizer, schedule, epochs and early stopping, with frozen-encoder runs cached;
* random-init backbones and raw windows as controls.

**Measurements** (`scripts/summarize_results.py`, `scripts/analyze_layers.py`, `scripts/profile.py`):

| aspect | measure |
|---|---|
| accuracy | val MAE/RMSE/R² with structure-bootstrap CIs; paired differences vs G-B |
| small strains | MAE in `very_low` and `low` bands; exact-zero predictions |
| peak geometry preserved | relative token change vs strain (Spearman), token-change ↔ peak co-location (`tok_peak_rho`), linear-probe MAE per layer |
| frozen feature sensitivity | layer-wise relative L2 / cosine change between ideal and perturbed |
| cost | token count, trainable parameters, patterns/s (encode and train), peak memory, cache bytes per pattern |

**Four-grid synthetic study** (`configs/data/synthetic_grid_study.yaml`, `matrix_grid_study.yaml`):
identical peak lists rendered on 10–80/0.02, 10–80/0.01, 5–90/0.02, 5–90/0.01. It separates the effect of
**angular range** (missing 5–10° and 80–90° peaks) from that of **sampling step** (0.02° vs 0.01°). On
5–90/0.01 all methods reduce to the native pretrained input, which gives the upper reference. The CPU subset
uses 41 patterns per structure and 40 structures; scale `n_per_structure` up on the DGX.

## 4. Experiment groups (Production DB v1; `configs/experiments/matrix_production_v1.yaml`)

| group | question | runs |
|---|---|---|
| G1 | How far do label-free physics + a linear model get? | constants, Bragg-warp scan, peak matching, Bragg fit, ridge on 23 physics features |
| G2 | Does pretraining help, and where does the signal live? | D1 and A with pretrained vs random-init encoders, raw-window model; `analyze_layers.py` probes per layer |
| G3 | Which paired comparison works best on frozen features? | A, B (expand, last-4), C, D1, D2, D3, E, F, independent paired CNN |
| G4 | How much fine-tuning? | D2 with pool / last2 / last4 / full (gradient checkpointing) |
| G5 | Which checkpoint? Overlap effects? | mp20 vs mpfull × cag vs aug × bispec vs direct, stratified by pretraining membership |
| G6 | Data efficiency | 5, 10, 25, 50, 100 % of train structures; physics MLP at 5 % |
| G7 | Targets and uncertainty | multi-target (rms + axis strains), Gaussian NLL head with calibration |
| GRID | Grid adaptation (§3) | G-A, G-C, G-C + missing embedding, G-D adapter / non-overlap / random / last-4, G-D0 |

Run order on the DGX: G1 → layer-wise analysis → GRID → G2 → G3 → G4 → G5/G6/G7. Decisions made between
groups (best layer, best grid method, best readout) are recorded in `PROGRESS.md` together with the
validation evidence behind them.

## 5. Pretraining-overlap controls

60 of the 100 Production DB v1 test structures (and 473 of the 800 train structures) are in the MP-full
*training* split of the default checkpoint (`RESEARCH_BACKGROUND.md` §5). Therefore:

* every Production result table includes MAE stratified by `mpfull_split ∈ {train, val, test}` membership.
  The membership file is written by `validate_dataset.py`; join it on `structure_index`;
* G5 compares `mp20_*` checkpoints (15 test structures seen);
* random-init and raw-window controls bound what pretraining contributes at all.

A large gap between "seen" and "unseen" structures would indicate memorisation of pretraining structures
and would limit claims of transfer.

## 6. Confirmatory test evaluation

After the validation-based phases finish, fix (and commit to `PROGRESS.md`) at most 5 finalists: the best
physical baseline, the best frozen model, the best fine-tuned model, the best grid method if it differs, and
the collaborator's Model C (checkpoint pinned in `collab_model_c_eval.yaml`). Then, once:

```bash
python scripts/evaluate.py --run outputs/prod_v1/<run> --split test --confirm-test
python scripts/run_baselines.py --data "$SIMXRD_PRODUCTION_V1_ROOT" --out outputs/prod_v1/g1_baselines_test --test
```

Report all finalists, including those that lose, with paired structure-bootstrap differences.

## 7. Cross-validation, augmentation and robustness evaluation

* **Structure-level cross-validation**: `data.cv: {folds: K, fold: i, seed: s}` re-partitions the *train + val*
  structures into K folds (`cv_fold_structures`); fold i is the validation set. Test structures can never enter
  (`PairedSplit` raises if `test` is a source of a non-test split). Use it to confirm rankings that were found on the
  single validation split, which is reused by every experiment.
* **Data-efficiency curves**: `data.train_structure_fraction` (and `--train-structure-fraction` in
  `scripts/train_collab_cnn.py`, which selects the identical structure subset).
* **Training-time augmentation**: `training.augment` is a list of corruption specs
  `{kind, level (scalar or [lo, hi]), signed, prob}` from `simxrd_ml.data.corruptions`, applied on the device to each
  training batch only (never to validation); it cannot be combined with the feature cache. Reference side:
  `ref_drop`, `ref_intensity`, `ref_jitter`, `ref_scale` (lattice mis-scale), `ref_extra`, `ref_swap`. Measured side:
  `noise`, `poisson`, `background`, `zero_shift`, `broaden`, `impurity`.
* **Robustness evaluation**: `scripts/robustness_eval.py` evaluates trained runs (and collaborator-format
  checkpoints) on the validation split with one corruption at a time and writes `robustness.csv` / `.md` with one
  row per model, target and severity. Labels are unchanged; the test split is never read.

* **Symmetry-aware training and evaluation**: for axis-labelled targets set `data.reflections.symmetry_orbit=true`
  and `training.loss_symmetry=orbit_min`. Metrics are then errors to the nearest symmetry-equivalent label; say so
  wherever they are reported, and compare models only on the same structure subset.
* **Physics baseline**: `scripts/physics_lattice_refine.py` (validation or train only; instrument profile calibrated
  on unstrained training patterns). **Geometric audit**: `scripts/v2_identifiability_audit.py`.

* **Propose-then-refine**: `scripts/physics_lattice_refine.py --init-predictions <predictions_val.csv> [more.csv]
  [--random-starts N] [--escalate wide|full]` refines locally around a model's estimate; `scripts/cell_refine6.py`
  does the same for the six lattice-parameter ratios with optional `--known` ratios held fixed;
  `scripts/seeded_failure_analysis.py` classifies failures; `scripts/propose_refine_bench.py` compares proposal,
  seeded and full refinement under the measured-side corruptions with timing and peak GPU memory. All refuse or
  never read the test split. Quote timings only from runs on an idle GPU.

## 8. What CPU smoke runs can and cannot show

The development environment has no GPU and no Production arrays. CPU runs use the small synthetic
grid-study data (24/8/8 structures). They verify that the pipeline works end to end and give rough signals.
They are not evidence about Production DB performance, and `PRELIMINARY_RESULTS.md` labels them so.
