# Next steps (ordered)

## On the DGX (first session)

1. `setup_env.sh` → `doctor.py --require-cuda --gpu-smoke` → `pytest -m "cuda or pretrained"`. Record
   versions, bf16 deviation and `profile.py` throughput/memory in `PROGRESS.md` and replace the estimates in
   `SCALABILITY.md`.
2. Validate Production DB v1 in place (`validate_dataset.py --profile production_v1`) and keep the
   pretraining-overlap table.
3. Run G1 baselines and `analyze_layers.py` on v1 (3000 pairs per split, all grid methods, pretrained and
   random). Confirm or revise the block-9 readout on real data.
4. Run the GRID group with 3 seeds and decide the default grid method from validation, with paired
   structure-bootstrap tests against G-B. Record the decision.
5. Run G2–G7. Write the finalists into `PROGRESS.md`, then do the single confirmatory test evaluation
   (`EXPERIMENT_PROTOCOL.md` §6), stratified by pretraining membership.
6. Evaluate the collaborator's Model C on the same validation split and add it to the paired comparisons.
   Its hash is pinned in the config, and the file is on `main` at
   `model_cnn/model_baseline/runs/model_c_production_v1/best_model.pt`:
   `python scripts/evaluate.py --config configs/experiments/collab_model_c_eval.yaml --split val model.checkpoint=<path>`.
   Our validation MAE should match their `history.csv` (0.000787 at epoch 9). If it does not, the loader
   or the preprocessing differs from theirs, and that must be resolved before any comparison.

## Modelling

* **Token readout is the main lever.** The CPU study shows that the pretrained pooled embedding carries
  little linearly decodable strain information, while mid-depth tokens carry a lot. Next:
  multi-layer token readouts (E with blocks 3–10), D2 on block 9 with larger radius, and partial
  fine-tuning of blocks ≤ 9 only (truncating the encoder after block 9 also cuts cost by about 25 %;
  `stop_early` already supports it).
* **Physics + learning.** Ridge on the 23 label-free features is a strong baseline on clean data. Combine:
  F with token features; learned peak-shift fields from D2's attention offsets; Bragg-consistent
  auxiliary losses (predicted plane strains must satisfy Δ2θ = −2ε tan θ for matched peaks).
* **Tensor target.** Predict the 6 Green–Lagrange components (`gl_*`, canonical frame) with symmetry-aware
  losses, and derive strain_rms consistently from the tensor.
* **Uncertainty.** Gaussian NLL heads are implemented. Add deep ensembles over seeds and conformal
  calibration on validation, and report coverage by strain band.
* **Other perturbations.** Crystallite size (Scherrer width), microstrain (tan θ width), texture
  (March–Dollase intensities) and background. The synthetic generator already has size and microstrain
  broadening parameters; add per-sample sampling plus labels, then multi-target training with masks.

## Grid independence (G-E, longer term)

* Angle-aware positional encoding: evaluate the sinusoidal table at each window's true centre 2θ (or Q)
  instead of an integer row, so arbitrary grids and wavelengths map continuously. Fine-tune briefly on
  multi-grid synthetic data to align with the fixed table.
* A resolution-conditioned tokenizer trained on the same structures rendered at several steps (the four-grid
  generator already produces such paired renderings).
* Experimental data: instrument profile (pseudo-Voigt, Kα2), zero-shift and sample-displacement
  corrections. These dominate real peak shifts at the 0.01° level and must be modelled before any
  claim on measured patterns.

## Engineering

* Sharded array reader for v2 (`SCALABILITY.md` §3); optional float32 derived copy if profiling shows I/O
  bound.
* Fixed per-token reduction cache (16–32 channels) for v2-scale token models.
* Multi-GPU is not relevant for DGX Spark (single GB10). Keep the single-device loop simple.
