# Scalability: Production DB v2 (≈4.46 M patterns, ≈580 GB)

All figures marked *measured* come from the CPU development container or from exact byte arithmetic.
Anything about DGX throughput is an **estimate to be replaced by `scripts/profile.py` output on the
machine**.

## 1. Sizes

| quantity | value | basis |
|---|---|---|
| v1 perturbed intensities | 30 000 × 3500 × 8 B = 0.84 GB (float64) | measured shape/dtype |
| v2 perturbed intensities | 4.46 M × 3500 × 8 B ≈ **125 GB** (float64), 62 GB as float32 | arithmetic |
| v2 announced total | ≈ 580 GB | collaborator. The remainder must be other per-sample arrays (lattices, extra channels, …); confirm with `validate_dataset.py` once the format is known |
| encoder forward cost | G-A 8.0, **G-B 6.4**, G-D non-overlap 2.9 GFLOP per pattern | *measured* (`torch.utils.flop_counter`) |
| one frozen pass over v2 (G-B) | 4.46 M × 6.4 GFLOP ≈ **2.9 × 10¹⁶ FLOP** | arithmetic. At a sustained 20 TFLOP/s this is ≈ 24 min, at 5 TFLOP/s ≈ 1.6 h. The real rate must be measured |
| cache, pooled (256-d) | 0.5 KB/pattern fp16 → 2.3 GB for v2 | arithmetic |
| cache, one token layer (278 × 256) | 142 KB/pattern fp16 → **≈ 635 GB** for v2 (285 KB fp32 → 1.27 TB) | arithmetic |
| cache, one token layer, v1 | 31 000 × 142 KB ≈ 4.4 GB fp16 | arithmetic |

## 2. Principles

1. **Never copy the dataset.** The loader memory-maps the arrays read-only in place
   (`np.load(mmap_mode="r")`), whether the root holds the files or a `merged/` directory. Nothing is
   converted, unpacked or duplicated.
2. **Lazy batched reads.** `PairedSplit.__getitem__(list)` reads each batch with one sorted, de-duplicated
   fancy-index into the memmap. The ideal pattern is read once per structure per batch.
3. **Locality-aware shuffling.** `training.shuffle_block: 4096` (`BlockShuffleSampler`) shuffles contiguous
   blocks of rows and then rows within each block. Each batch touches a few contiguous regions of the
   125–580 GB arrays instead of random pages. For v2 this is the difference between sequential NVMe reads
   and random 28 KB reads that miss the page cache. Rows of a split are sorted by `xrd_row`, so blocks are
   contiguous on disk.
4. **Reference patterns are encoded once.** v1 has 1000 references for 30 000 perturbed patterns; the
   feature cache and the paired models never recompute them per sample.
5. **Selective caching.** The cache stores only the layers a model needs, keyed by checkpoint SHA256, grid
   adapter, dataset identity, layers and dtype. It is resumable (done-masks) and refuses trainable or
   stochastic backbones. Budget for v2:
   * pooled-only models (A, C, F): cache everything (2.3 GB);
   * token models (D1/D2/E): **do not cache full token tensors for all 4.46 M patterns** (≈ 635 GB).
     Options in order of preference: (a) cache tokens for a structure subset chosen by the data-efficiency
     curve (G6 on v1 shows how many structures are needed); (b) encode on the fly with the frozen encoder in
     bf16, at about one forward pass per pattern per epoch, which is compute-bound but storage-free;
     (c) cache a **fixed** per-token reduction (e.g. a projection learned on v1 and then frozen) to 16–32
     channels: 278 × 32 × 2 B = 18 KB/pattern → ≈ 79 GB;
   * fine-tuned encoders cannot be cached; their cost is one forward plus backward pass per pattern per
     epoch (roughly 3× the forward FLOPs, or about 4× with gradient checkpointing).
6. **Batched GPU inference** for caching and evaluation (`training.feature_cache.batch_size: 256`, bf16
   autocast). `profile.py --find-max-batch` finds the limit without touching other processes.
7. **Sequence length is a lever, not a guarantee.** G-D non-overlap halves the tokens (139) and cuts FLOPs
   2.2× (*measured*). On CPU it was ~8× faster per encode in a contended measurement, but GPU speedups at
   this size depend on kernel efficiency and must be measured (`profile.py`).

## 3. Planned for v2 (format not yet known)

* **Shard reader.** If v2 ships as multiple `perturbed_xrd_*.npy` shards, add a `ShardedArray` with the
  same `__getitem__` semantics (global row → (shard, local row) through a manifest of row offsets) and
  plug it into `PairedXRDData`. The rest of the pipeline indexes rows only.
* **float32 view.** If v2 is float64, convert once to a float32 *derived* copy only if I/O-bound
  profiling shows it pays off (62 GB vs 125 GB). Record it as a derived artifact with source hashes. Never
  overwrite the original.
* **Validation at scale.** `validate_dataset.py` scans arrays in chunks (constant memory). Full SHA256
  hashing of 580 GB is optional (`--hash`) and slow; run it once in the background.
* **Throughput target.** To train a frozen-token model on all of v2 at one epoch per hour requires about
  1.2 k patterns/s. Compare with `profile.py` (`encode`, bf16) on the DGX before committing to on-the-fly
  encoding instead of caching.

## 4. Measured CPU reference (development container, 4 vCPU, contended)

| operation | value |
|---|---|
| G-B frozen encode, batch 8 | 3.3 patterns/s (other jobs running) |
| G-D non-overlap encode, batch 8 | 26.7 patterns/s (same conditions) |
| G-D non-overlap adapter training step, batch 8 | 17.2 patterns/s |
| physical feature extraction | ≈ 30 pairs/s on 4 processes (1640 pairs in 53 s) |
| feature cache build (G-B pooled, 1680 patterns) | ≈ 1 min |

These numbers are only for orientation and say nothing about GB10 performance.
