# Data format

All datasets used by this repository, whether Production DB v1, Production DB v2 (in generation) or the
synthetic development data, follow one on-disk schema, `simxrd-paired/1`. It is the Production DB v1 layout,
so v1 needs **no conversion**.

## 1. Layout

```
<root>/                         # any name, e.g. SimXRD_dataset_v1/
  ideal_xrd.npy                 (S, n_bins)   one ideal (reference) pattern per structure
  perturbed_xrd.npy             (N, n_bins)   perturbed patterns
  lattice_before.npy            (N, 3, 3)     optional; rows are lattice vectors a, b, c (Å)
  lattice_after.npy             (N, 3, 3)     optional
  structures.csv                one row per structure
  samples.csv                   one row per perturbed pattern
  merge_manifest.json           Production DB v1 manifest   (or)
  dataset_manifest.json         synthetic / generic manifest (grid, wavelength, profile, provenance)
```

`data.root` may point to:

1. the directory that **directly** contains these files (the Google-Drive folder `SimXRD_dataset_v1` layout), or
2. a parent directory containing `merged/` (the collaborator's `production_1000x30_v1/merged` layout).

The directory name is never interpreted (`simxrd_ml.data.paired.resolve_dataset_root`). Point the loader at
the data in place: it opens the arrays read-only with `mmap_mode="r"` and never writes to the dataset
directory. **Do not copy** 580 GB to make a layout fit.

```bash
export SIMXRD_PRODUCTION_V1_ROOT=/data/SimXRD_dataset_v1       # or the parent of merged/
python scripts/validate_dataset.py --root "$SIMXRD_PRODUCTION_V1_ROOT" --profile production_v1
```

## 2. Required columns

| file | required | used if present |
|---|---|---|
| `structures.csv` | `structure_index`, `ideal_xrd_row`, `split` | `mp_id` (pretraining-overlap audit), `crystal_system`, `space_group_number`, `formula`, … |
| `samples.csv` | `xrd_row`, `structure_index`, `split` | target columns (`strain_rms`, `strain_a/b/c`, `delta_alpha/beta/gamma`, …), `deformation_mode`, `rms_group`, `crystal_system`, `<target>_mask` |

Enforced on load (`PairedXRDData`):

* `split` values are normalized (`validation`/`valid` → `val`) and **must agree** between a sample and its
  structure. Splits are always taken from the files, never re-drawn.
* sample → reference mapping goes **only** through `structures.ideal_xrd_row`. Production DB v1 happens to
  have `structure_index == ideal_xrd_row`; nothing relies on that.
* row indices are range-checked against the arrays; `structure_index` and `xrd_row` must be unique.
* model inputs are only the two patterns (`ideal`, `perturbed`). Lattices and metadata are reachable only
  through explicit calls (`data.lattices(rows)`) for labels and analysis.

## 3. Angular grid and wavelength

The grid is resolved in this order: config `data.grid` → manifest `grid` → the documented Production DB v1
default (`10.00–79.98°, 0.02°, 3500 points`) when the provenance is `production` and the array has 3500 bins.
Anything else raises an error; there is no silent guessing.

**Production DB v1/v2 wavelength and line profile are not yet confirmed by the collaborator**
(`configs/data/production_v1.yaml: wavelength: null`). The upstream pretraining simulator used pymatgen's
`CuKa` = 1.54184 Å (weighted Kα1/Kα2) and a Gaussian profile with Caglioti U, V, W = 0.05, −0.06, 0.07.
Every grid adapter therefore defaults to "same wavelength as pretraining". If the production wavelength
turns out to differ, set `grid_adapter.wavelength_src` and the window sampler (G-E) maps the angles through
d-spacing (`sin θ' = (λ'/λ) sin θ`). Peak widths and intensities are not re-simulated.

## 4. Targets

Targets are declared in YAML and resolved by `simxrd_ml.data.schema.resolve_targets`:

```yaml
data:
  targets: [strain_rms]                       # registered name
  # targets: [{name: strain_rms, scale: 100, loss: mse}, strain_a, strain_b, strain_c]
  # targets: [{name: crystallite_size_nm, column: size_nm, scale: 0.01, constraint: nonnegative}]
```

| field | meaning |
|---|---|
| `column` | CSV column (default = name) |
| `unit` | documentation |
| `scale` | model space = physical × scale (strain_rms: ×100, the collaborator's convention) |
| `constraint` | `nonnegative` (softplus output) or `unconstrained` |
| `valid_range` | values outside it raise an error (catches unit mistakes) |
| `loss`, `weight` | per-target loss and weight in multi-target training |

Missing columns or `NaN`/`<column>_mask = False` entries are **masked** in the loss and metrics, which
supports datasets where only some samples carry a label (crystallite size, texture). Every prediction file
is written in **physical units**.

**Label definitions** (`simxrd_ml.physics.strain`; recomputed from lattices by `validate_dataset.py`):

* `strain_a/b/c = |a1|/|a0| − 1` (lattice-axis length strains), `strain_rms = sqrt(mean(strain_a², strain_b², strain_c²))`.
  This is a scalar summary of anisotropic *cell* deformation, **not** microstrain or peak broadening.
* `hydrostatic_strain = (V1/V0)^(1/3) − 1`.
* `gl_xx … gl_xy`: Green–Lagrange tensor `E = (FᵀF − I)/2` with `L1 = L0 Fᵀ`, expressed in a canonical
  (QR) lattice frame so that it does not depend on how the cell is oriented in Cartesian space. Suitable
  for the future 6-component tensor target.
* Production DB v1 changes only axis lengths (cell angles unchanged, shear = 0), so `strain_a/b/c` fully
  describe its deformation.

## 5. Production DB v1 (verified from the shipped metadata; arrays not available in the dev environment)

| item | value |
|---|---|
| ideal / perturbed | (1000, 3500) / (30000, 3500), float64, max intensity 100 |
| grid | 10.00–79.98°, 0.02° |
| splits | 800 / 100 / 100 structures = 24 000 / 3 000 / 3 000 patterns; labels `train`/`validation`/`test` |
| samples per structure | 30 |
| `samples.csv` | identical to `strain_plan_1000x30_v1.csv` (checked) |
| pretraining overlap | all 1000 `mp_id`s occur in the upstream MP-full splits: 597 in `mpfull_train`, **including 60 of the 100 downstream test structures**; 175 in `mp20_train` (15 test). See `docs/RESEARCH_BACKGROUND.md` §5 |

Validation profile: `--profile production_v1` additionally checks the exact counts and shapes above.

## 6. Production DB v2 (in generation since 2026-12-02)

Announced as ~4.46 M perturbed patterns on the **same fixed grid** (10–80°, 0.02°, 3500 points), ~580 GB,
~15 days of generation. The grid is fixed: adapting the model to the data is this project's job
(`docs/ARCHITECTURES.md` §2). The format and file split of v2 are not yet known. If v2 ships as the same
7 files, everything here works unchanged with lazy mmap access. If v2 is sharded, see
`docs/SCALABILITY.md` §3 for the planned shard reader. Run `validate_dataset.py` without `--hash` on the
first transfer (hashing 580 GB takes hours) and with `--quick` for a metadata-only pass.

## 7. Synthetic data (development, tests, controlled grid study)

`scripts/generate_synthetic_dataset.py` writes the same schema plus a `dataset_manifest.json`
(`provenance: synthetic_dev` or `fixture`). Every result table carries the provenance string, so synthetic
numbers cannot be mistaken for Production DB results.

* Structures: 40 (14 pymatgen-bundled Materials-Project test structures, 24 literature prototypes, 2
  labelled fictitious triclinic cells), covering all 7 crystal systems. COD was unreachable from the
  dev environment.
* Deformation modes: `zero`, `hydrostatic`, `uniaxial`, `anisotropic` axis strains, RMS up to 1 %, half of
  the samples ≤ 0.2 % (the small-strain regime).
* Rendering: pymatgen peak list at 1.54184 Å → Gaussian (or pseudo-Voigt) profiles with Caglioti
  broadening plus optional Scherrer size broadening, max-normalized to 100. Optional background and noise.
* **Multi-grid rendering**: the *same* peak list for each (structure, perturbation) is rendered onto
  several grids. `configs/data/synthetic_grid_study.yaml` produces the four-grid study
  `10–80/0.02, 10–80/0.01, 5–90/0.02, 5–90/0.01` with identical structures, perturbations and splits.
* Splits are structure-level and stratified by crystal system.
* `configs/data/synthetic_fixture.yaml`: a lattice-only tiny fixture (no pymatgen; peak positions are correct,
  intensities are not physical). Used by tests only.
