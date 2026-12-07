# Model C — Paired XRD Strain RMS CNN (Collaboration Notes)

**Research snapshot:** November 2026  
**Purpose:** Share the implemented reference-guided CNN baseline, training pipeline, checkpoint, and interactive inference demo.  
**Dataset:** SimXRD Production DB v1 (already shared separately; intentionally excluded from this archive).

## 1. What the model does

Model C is a **1D CNN regression model** that takes a matching pair of XRD profiles:

- **Channel 0:** ideal XRD for the crystal structure
- **Channel 1:** perturbed XRD for the *same* crystal structure

Each profile contains **3,500 intensity values** on the 2θ grid **10.00–79.98° with 0.02° spacing**. Batched input has shape `(B, 2, 3500)`. The model predicts **one scalar lattice-axis strain RMS**, not a probability distribution or a complete strain tensor.

During training, the target is multiplied by **100** and optimized with **MSE loss**. The scale is inverted at inference to report strain RMS in its original dimensionless units.

## 2. Architecture

We reused the single-channel Model A backbone and changed **only the first Conv1d input channels from 1 to 2**, with a freshly initialized Model C and a separate training run:

```text
[Ideal XRD (3500), Perturbed XRD (3500)]
                    |
           Input (B, 2, 3500)
                    |
             Conv1d + ReLU
             2 -> 16 channels
                    |
             Conv1d + ReLU
             16 -> 32 channels
                    |
              Average Pooling
                    |
             Conv1d + ReLU
             32 -> 64 channels
                    |
          Adaptive Average Pooling
                    |
           Flatten + Linear
                    |
          Representation z (64)
                    |
              Regression Head
                    |
          Scaled Strain RMS (B, 1)
```

The actual layer sizes, ordering, and forward method are defined by the included source files (especially `strain_cnn_v1.py`). **537,553 trainable parameters** for Model C versus **537,441** for Model A (+112). The model is still **1D CNN**, not a 2D CNN.

## 3. Files and dependencies

The archive retains paths relative to the `SimXRD/` repository root:

| Relative path | Purpose |
| --- | --- |
| `model_baseline/strain_cnn_v1.py` | Original Model A CNN backbone; **required** because Model C inherits it. |
| `model_baseline/strain_cnn_model_c.py` | Model C class; modifies first Conv1d to two input channels. |
| `model_baseline/production_dataset_v1.py` | Original dataset helper and `DATA_ROOT` location; **required** by the paired loader. |
| `model_baseline/paired_dataset_v1.py` | Maps `structure_index -> ideal_xrd_row`, pairs ideal and perturbed arrays, returns scaled strain label; preserves structure-level splits. |
| `model_baseline/train_model_c_production_v1.py` | Production training, validation, best-checkpoint selection, config and history output. |
| `model_baseline/slurm_train_model_c_v1.sh` | HANS SLURM launcher; paths/environment are cluster-specific. |
| `model_baseline/runs/model_c_production_v1/best_model.pt` | **Trained checkpoint** (best epoch 9); needed for inference without retraining. |
| `model_baseline/runs/model_c_production_v1/config.json` | Saved training configuration. |
| `model_baseline/runs/model_c_production_v1/history.csv` | Epoch-by-epoch training history. |
| `model_baseline/live_demo_model_c.py` | Interactive Test XRD selector, two-channel input preview, actual CNN forward pass, result PNG. |
| `model_baseline/demo_outputs_model_c/...` (if present) | Optional example PNGs for Test indices 1, 16, and 26. |

**Input dataset (not included):**

```text
db_expansion/dataset_v1/production_1000x30_v1/merged/
  ideal_xrd.npy       (1000, 3500)
  perturbed_xrd.npy  (30000, 3500)
  samples.csv
  structures.csv
```

`paired_dataset_v1.py` expects the CSV labels `train`, `validation`, `test` internally, and its public API accepts `"train"`, `"val"`, `"test"`. Each structure contributes 30 perturbed patterns. The structure-level split is **800/100/100 structures**, or **24,000/3,000/3,000 XRD patterns**.

## 4. Run inference with the existing checkpoint

Run from the `SimXRD/` root, with the Production DB v1 present at the expected location and the appropriate Python environment (PyTorch, NumPy, Matplotlib and dependencies used by the imported source):

```bash
python -m model_baseline.live_demo_model_c
```

In the interactive menu, choose one of seven ground-truth strain ranges, all 3,000 Test XRDs, or a direct Test index (0–2999). The program first saves an **ideal + perturbed input preview**, then **runs the CNN forward pass when Enter is pressed**, and finally saves the predicted strain RMS and ground-truth comparison.

Outputs go to:

```text
model_baseline/demo_outputs_model_c/test_index_N/
  input_test_N.png
  result_test_N.png
```

For a quick reproducible example, use Test indices `1`, `16`, and `26`, which all share **structure_index=11 / ideal_xrd_row=11**, but have different strain labels.

**Important:** The menu uses known test-set labels to organize examples, but **the CNN receives only the two XRD channels**, never the ground-truth strain label. The label is revealed only for post-inference evaluation. In a real experimental measurement, these labels would not be available for organizing the menu.

## 5. Verified benchmark results (user-run HANS experiments)

Both models were evaluated on the same **3,000 synthetic test patterns from 100 held-out structures**:

| Metric | Model A: perturbed only | Model C: ideal + perturbed |
| --- | ---: | ---: |
| Test MAE | 0.00235469 | **0.00075169** |
| Test RMSE | 0.00275961 | **0.00102263** |
| Predicted strain std. | 0.00103792 | **0.00270327** |

Model C reduced **Test MAE by 68.08%** and **Test RMSE by 62.94%** compared with Model A. Prediction spread is much closer to the true-label spread (true standard deviation **0.00282041**), mitigating Model A's strong regression-to-the-mean behavior.

Same-structure Test examples:

| Test index | Ground truth | Model A prediction | Model C prediction |
| --- | ---: | ---: | ---: |
| 1 (small) | 0.00060007 | 0.00259493 | 0.00033497 |
| 16 (medium) | 0.00417755 | **0.00351318** | 0.00197621 |
| 26 (large) | 0.00903510 | 0.00295822 | **0.00726986** |

Although Model C performs better **on average in every strain bin**, Model A is more accurate for **individual** examples such as index 16.

Training: Adam optimizer, learning rate `1e-4`, batch size 32, 10 epochs maximum, early-stopping patience 4, seed `20261102`, checkpoint selected by **minimum validation MSE (epoch 9)**. The learning rate, target scale, dataset and primary CNN architecture were kept comparable to Model A.

## 6. What is not solved yet

- The ideal reference is the **correct simulated ideal XRD for the same structure**, provided explicitly. The model does **not** identify the structure or reconstruct the ideal XRD from raw measurement data by itself.
- Results are for a **controlled synthetic strain-only dataset**, not a validated experimental-XRD workflow.
- This is **deterministic scalar regression**, not calibrated probabilistic inference.
- Some outputs fall outside the training target range (92 negative predictions and 14 over 0.01 in the Model C Test evaluation). No post-hoc clipping was applied in the reported results.
- The model predicts **lattice-axis strain RMS**; this is distinct from full strain tensor and microstrain-induced peak broadening.

## 7. Notion implementation notes

More detailed architecture, dataset mapping, training curves, figures and evaluation discussion:

- Model C — Training, Evaluation & Comparison: https://app.notion.com/p/Model-C-Paired-XRD-Strain-Inference-Training-Evaluation-Comparison-Eng-420769002b72812fa476e05fc7b76c5d?source=copy_link
- Model A — System Architecture & Codebase: https://app.notion.com/p/Model-A-System-Architecture-Codebase-Training-Live-Inference-Workflow-Eng-420769002b7281868cc5fbaae5836bf2?source=copy_link

