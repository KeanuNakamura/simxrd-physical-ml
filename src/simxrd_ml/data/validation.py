"""Read-only dataset validation and leakage audits.

``validate_dataset`` never raises on a data problem: every check is reported as
``{"ok": bool, "detail": str, ...}`` under ``report["checks"]`` and ``report["ok"]`` is the conjunction of the
failing-capable checks. Checks: file presence, manifest/grid resolution (via ``PairedXRDData``), shapes and
dtypes, finite values (chunked scan, constant memory), required columns, split labels, split agreement and
structure-level disjointness, unique ids, row ranges and the structure → ideal-row mapping, label ranges,
labels recomputed from the lattice matrices, exact duplicate reference patterns across splits (fails) and
near-duplicates (reported, does not fail: polymorphs can legitimately be similar), optional expected profile
(``PRODUCTION_V1_EXPECTED``) and optional SHA256 of every file.

``pretraining_overlap`` maps each structure's ``mp_id`` to the upstream MP-20 / MP-full split lists
(``<family>_<split>_ids.txt``), i.e. which structures the pretrained checkpoints were fitted on.
"""

from __future__ import annotations

import time
import traceback
from pathlib import Path

import numpy as np
import pandas as pd

from simxrd_ml.data.paired import (
    ARRAY_FILES,
    CSV_FILES,
    LATTICE_FILES,
    MANIFESTS,
    SAMPLE_COLUMNS,
    SPLITS,
    STRUCTURE_COLUMNS,
    normalize_split,
    resolve_dataset_root,
)
from simxrd_ml.data.schema import KNOWN_TARGETS
from simxrd_ml.utils.io import sha256_file

# Production DB v1 as documented by the collaborator and verified from the shipped metadata (DATA_FORMAT.md §5)
PRODUCTION_V1_EXPECTED = {
    "n_structures": 1000,
    "n_samples": 30000,
    "n_bins": 3500,
    "dtype": "float64",
    "samples_per_structure": 30,
    "structures_per_split": {"train": 800, "val": 100, "test": 100},
    "samples_per_split": {"train": 24000, "val": 3000, "test": 3000},
}

# SHA256 of the metadata shipped on GitHub (origin/main SimXRD_dataset_v1/, = references/production_db_v1_metadata/);
# samples.csv also equals merge_manifest.json["sampling_plan_sha256"]. A real Production v1 copy must match these.
PRODUCTION_V1_METADATA_SHA256 = {
    "samples.csv": "cdd5b35f1993e0fdf7c9f8b81b94bd53e9699fa721304d49eaae7721b50ade7b",
    "structures.csv": "f7ea578ff03193ae5e29e3b931e85cacb012d1f91d164e2ff3fccf80d4ebac90",
}
LFS_POINTER_PREFIX = b"version https://git-lfs"


def array_file_problem(path: Path) -> str | None:
    """Why an .npy file is not a real array (Git-LFS pointer, truncated or not NumPy), or None if it is."""
    with open(path, "rb") as fh:
        head = fh.read(64)
    if head.startswith(LFS_POINTER_PREFIX):
        return "Git-LFS pointer file, not data (run `git lfs pull` or download the real file)"
    if not head.startswith(b"\x93NUMPY"):
        return "not a NumPy .npy file"
    try:
        a = np.load(path, mmap_mode="r")
    except ValueError as e:  # header larger than the file: truncated download
        return f"unreadable/truncated: {e}"
    expected = a.dtype.itemsize * int(np.prod(a.shape))
    if path.stat().st_size < expected:
        return f"truncated: {path.stat().st_size} bytes < {expected} needed for {a.shape} {a.dtype}"
    return None


# label recompute tolerances (absolute)
LABEL_TOL = {"delta_alpha": 1e-5, "delta_beta": 1e-5, "delta_gamma": 1e-5}
DEFAULT_LABEL_TOL = 1e-7
NEAR_DUP_COS = 0.999
NEAR_DUP_MAX_REFERENCES = 20000
PRETRAINING_FAMILIES = ("mpfull", "mp20")


# --------------------------------------------------------------------------------------------- overlap
def read_id_list(path: Path) -> list[str]:
    ids = []
    for line in Path(path).read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        ids.append(line.split("\t")[0].split()[0])
    return ids


def pretraining_overlap(structures: pd.DataFrame, splits_dir: str | Path) -> pd.DataFrame:
    """Per structure: ``mpfull_split`` / ``mp20_split`` ∈ {train, val, test, none}.

    Reads ``<family>_<split>_ids.txt`` (missing files count as empty). An id listed in several splits of
    one family takes the first of train, val, test.
    """
    splits_dir = Path(splits_dir)
    cols = [c for c in ("structure_index", "mp_id", "split") if c in structures.columns]
    out = structures[cols].copy().reset_index(drop=True)
    ids = structures["mp_id"].astype("string").str.strip() if "mp_id" in structures.columns else \
        pd.Series([pd.NA] * len(structures), dtype="string")
    ids = ids.reset_index(drop=True)
    for fam in PRETRAINING_FAMILIES:
        member: dict[str, str] = {}
        for sp in SPLITS:
            f = splits_dir / f"{fam}_{sp}_ids.txt"
            if f.is_file():
                for i in read_id_list(f):
                    member.setdefault(i, sp)
        out[f"{fam}_split"] = [member.get(str(i), "none") if pd.notna(i) else "none" for i in ids]
    return out


# --------------------------------------------------------------------------------------------- helpers
def _chunks(n: int, bytes_per_row: int, budget: int = 256 << 20):
    step = max(1, budget // max(bytes_per_row, 1))
    for s in range(0, n, step):
        yield s, min(n, s + step)


def _scan(arr: np.ndarray) -> dict:
    nonfinite, mn, mx = 0, np.inf, -np.inf
    for s, e in _chunks(arr.shape[0], int(np.prod(arr.shape[1:])) * arr.dtype.itemsize):
        a = np.asarray(arr[s:e])
        fin = np.isfinite(a)
        nonfinite += int(a.size - fin.sum())
        if fin.any():
            mn, mx = min(mn, float(a[fin].min())), max(mx, float(a[fin].max()))
    return {"nonfinite": nonfinite, "min": mn, "max": mx}


class _Report:
    def __init__(self):
        self.checks: dict[str, dict] = {}

    def add(self, name: str, ok: bool, detail: str = "", **extra) -> None:
        self.checks[name] = {"ok": bool(ok), "detail": detail, **extra}

    def guard(self, name: str, fn) -> None:
        try:
            fn()
        except Exception as e:  # noqa: BLE001  (a failed check is reported, never raised)
            self.add(name, False, f"{type(e).__name__}: {e}", traceback=traceback.format_exc(limit=3))


# --------------------------------------------------------------------------------------------- validate
def validate_dataset(root, expected: dict | None = None, scan_arrays: bool = True, recompute_labels: bool = True,
                     hash_files: bool = False, duplicate_check: bool = True) -> dict:
    """Validate a paired dataset in place (read-only). Returns {"ok", "checks", "counts", ...}."""
    t0 = time.time()
    R = _Report()
    rep: dict = {"root": str(root), "checks": R.checks, "counts": {}}
    try:
        d = resolve_dataset_root(root)
    except FileNotFoundError as e:
        R.add("files_present", False, str(e))
        rep["ok"] = False
        return rep
    rep["root"] = str(d)
    present = {f: (d / f).is_file() for f in ARRAY_FILES + CSV_FILES + LATTICE_FILES + MANIFESTS}
    R.add("files_present", True, f"required present; lattices={'yes' if present[LATTICE_FILES[0]] else 'no'}; "
          f"manifest={[m for m in MANIFESTS if present[m]] or 'none'}", files=present)

    bad_files = {f: why for f in ARRAY_FILES + LATTICE_FILES if present[f] and (why := array_file_problem(d / f))}
    R.add("arrays_are_data", not bad_files, "; ".join(f"{f}: {w}" for f, w in bad_files.items())
          or "every .npy is a complete NumPy array (no LFS pointers, no truncation)")
    if bad_files:
        rep["ok"] = False
        return rep
    arrays = {f: np.load(d / f, mmap_mode="r") for f in ARRAY_FILES + LATTICE_FILES if present[f]}
    ideal, pert = arrays["ideal_xrd.npy"], arrays["perturbed_xrd.npy"]
    S, N = ideal.shape[0], pert.shape[0]

    def shapes():
        problems = []
        if ideal.ndim != 2 or pert.ndim != 2:
            problems.append(f"patterns must be 2-D: {ideal.shape}, {pert.shape}")
        elif ideal.shape[1] != pert.shape[1]:
            problems.append(f"bin count differs: {ideal.shape[1]} vs {pert.shape[1]}")
        for f in LATTICE_FILES:
            if f in arrays and arrays[f].shape != (N, 3, 3):
                problems.append(f"{f} {arrays[f].shape} != ({N}, 3, 3)")
        for f, a in arrays.items():
            if not np.issubdtype(a.dtype, np.floating):
                problems.append(f"{f} dtype {a.dtype} is not floating point")
        R.add("shapes_dtypes", not problems, "; ".join(problems) or
              f"ideal {ideal.shape} {ideal.dtype}, perturbed {pert.shape} {pert.dtype}",
              shapes={f: list(a.shape) for f, a in arrays.items()}, dtypes={f: str(a.dtype) for f, a in arrays.items()})

    R.guard("shapes_dtypes", shapes)

    if scan_arrays:
        def finite():
            stats = {f: _scan(a) for f, a in arrays.items()}
            bad = {f: s["nonfinite"] for f, s in stats.items() if s["nonfinite"]}
            R.add("finite", not bad, f"nonfinite values: {bad}" if bad else "all values finite", stats=stats)

        R.guard("finite", finite)

    # ---- metadata
    st = pd.read_csv(d / "structures.csv")
    sa = pd.read_csv(d / "samples.csv")

    def columns():
        miss = {"structures.csv": [c for c in STRUCTURE_COLUMNS if c not in st.columns],
                "samples.csv": [c for c in SAMPLE_COLUMNS if c not in sa.columns]}
        miss = {k: v for k, v in miss.items() if v}
        R.add("required_columns", not miss, f"missing {miss}" if miss else "ok")
        if miss:
            raise ValueError(f"missing columns {miss}")

    R.guard("required_columns", columns)
    if not R.checks["required_columns"]["ok"]:
        rep["ok"] = False
        return rep

    def split_labels():
        bad = []
        for name, df in (("structures", st), ("samples", sa)):
            raw = df["split"].astype(str)
            try:
                df["split"] = raw.map(normalize_split)
            except ValueError as e:
                bad.append(f"{name}: {e}")
        R.add("split_labels", not bad, "; ".join(bad) or
              f"normalized labels {sorted(set(st['split']))}")

    R.guard("split_labels", split_labels)

    def ids_and_ranges():
        problems = []
        if st["structure_index"].duplicated().any():
            problems.append("structure_index not unique")
        if sa["xrd_row"].duplicated().any():
            problems.append("xrd_row not unique")
        if st["ideal_xrd_row"].duplicated().any():
            problems.append("ideal_xrd_row shared by several structures")
        if (~st["ideal_xrd_row"].between(0, S - 1)).any():
            problems.append(f"ideal_xrd_row outside [0, {S})")
        if (~sa["xrd_row"].between(0, N - 1)).any():
            problems.append(f"xrd_row outside [0, {N})")
        if len(sa) != N:
            problems.append(f"samples.csv has {len(sa)} rows but perturbed_xrd.npy has {N}")
        if len(st) != S:
            problems.append(f"structures.csv has {len(st)} rows but ideal_xrd.npy has {S}")
        unknown = ~sa["structure_index"].isin(st["structure_index"])
        if unknown.any():
            problems.append(f"{int(unknown.sum())} samples reference unknown structures")
        R.add("ids_and_ranges", not problems, "; ".join(problems) or "ids unique, rows in range, mapping complete")

    R.guard("ids_and_ranges", ids_and_ranges)

    def split_agreement():
        m = sa[["structure_index", "split"]].merge(st[["structure_index", "split"]], on="structure_index",
                                                   suffixes=("", "_structure"), how="left")
        dis = int((m["split"] != m["split_structure"]).sum())
        multi = int((sa.groupby("structure_index")["split"].nunique() > 1).sum())
        mp_leak = 0
        if "mp_id" in st.columns:
            mp_leak = int((st.dropna(subset=["mp_id"]).groupby("mp_id")["split"].nunique() > 1).sum())
        ok = dis == 0 and multi == 0 and mp_leak == 0
        R.add("split_agreement", ok, f"{dis} sample/structure disagreements, {multi} structures in >1 split, "
              f"{mp_leak} mp_ids in >1 split")

    R.guard("split_agreement", split_agreement)

    counts = {
        "n_structures": int(S), "n_samples": int(N),
        "n_bins": int(pert.shape[1]) if pert.ndim == 2 else None, "dtype": str(pert.dtype),
        "structures_per_split": {str(k): int(v) for k, v in st["split"].value_counts().items()},
        "samples_per_split": {str(k): int(v) for k, v in sa["split"].value_counts().items()},
    }
    per_s = sa.groupby("structure_index").size()
    counts["samples_per_structure"] = {"min": int(per_s.min()), "max": int(per_s.max())} if len(per_s) else {}
    rep["counts"] = counts

    def loader():
        from simxrd_ml.data.paired import PairedXRDData

        data = PairedXRDData(d)
        rep["provenance"], rep["grid"], rep["grid_source"] = data.provenance, data.grid.to_dict(), data.grid_source
        R.add("loader", True, f"provenance={data.provenance}, grid {data.grid.start}+{data.grid.step}×{data.grid.n} "
              f"({data.grid_source})")

    R.guard("loader", loader)

    def label_ranges():
        bad = {}
        for name, t in KNOWN_TARGETS.items():
            if t.column in sa.columns and t.valid_range is not None:
                v = pd.to_numeric(sa[t.column], errors="coerce").to_numpy(float)
                lo, hi = t.valid_range
                n_bad = int(np.sum(np.isfinite(v) & ((v < lo) | (v > hi))))
                if n_bad:
                    bad[name] = n_bad
        R.add("label_ranges", not bad, f"out-of-range labels: {bad}" if bad else "all known labels in range")

    R.guard("label_ranges", label_ranges)

    if recompute_labels and all(f in arrays for f in LATTICE_FILES):
        def labels():
            from simxrd_ml.physics.strain import strain_labels

            rows = sa["xrd_row"].to_numpy(np.int64)
            order = np.argsort(rows)
            max_err: dict[str, float] = {}
            for s, e in _chunks(len(rows), 9 * 8 * 2, 64 << 20):
                r = rows[order[s:e]]
                lab = strain_labels(np.asarray(arrays["lattice_before.npy"][r]), np.asarray(arrays["lattice_after.npy"][r]))
                sub = sa.iloc[order[s:e]]
                for k, v in lab.items():
                    if k in sub.columns:
                        err = np.abs(pd.to_numeric(sub[k], errors="coerce").to_numpy(float) - v)
                        err = np.where(np.isfinite(err), err, np.inf)
                        max_err[k] = max(max_err.get(k, 0.0), float(err.max()) if err.size else 0.0)
            bad = {k: v for k, v in max_err.items() if v > LABEL_TOL.get(k, DEFAULT_LABEL_TOL)}
            R.add("labels_recomputed", not bad and bool(max_err),
                  (f"mismatch (max abs error) {bad}" if bad else f"{len(max_err)} label columns match lattices")
                  if max_err else "no label column to compare", max_abs_error=max_err)

        R.guard("labels_recomputed", labels)

    if duplicate_check:
        def duplicates():
            split_of_row = dict(zip(st["ideal_xrd_row"].to_numpy(), st["split"].to_numpy()))
            rows = np.array(sorted(split_of_row), dtype=np.int64)
            X = np.asarray(ideal[rows], dtype=np.float64)
            sp = np.array([split_of_row[r] for r in rows])
            hashes = pd.Series([hash(x.tobytes()) for x in X])
            exact = 0
            for _, grp in hashes.groupby(hashes):
                if len(grp) > 1 and len(set(sp[grp.index.to_numpy()])) > 1:
                    exact += 1
            R.add("duplicate_references", exact == 0,
                  f"{exact} groups of identical reference patterns span several splits")
            if len(rows) > NEAR_DUP_MAX_REFERENCES:
                R.add("near_duplicate_references", True, f"skipped ({len(rows)} references)", skipped=True)
                return
            Xn = X / np.clip(np.linalg.norm(X, axis=1, keepdims=True), 1e-12, None)
            pairs = []
            for s, e in _chunks(len(rows), len(rows) * 8, 128 << 20):
                C = Xn[s:e] @ Xn.T
                ii, jj = np.nonzero(C >= NEAR_DUP_COS)
                for i, j in zip(ii + s, jj):
                    if i < j and sp[i] != sp[j]:
                        pairs.append((int(rows[i]), int(rows[j]), float(C[i - s, j])))
            R.add("near_duplicate_references", True,
                  f"{len(pairs)} cross-split reference pairs with cosine >= {NEAR_DUP_COS} (informational)",
                  pairs=pairs[:100], warning=bool(pairs))

        R.guard("duplicate_references", duplicates)

    if expected:
        def profile():
            diffs = {}
            for k, v in expected.items():
                got = counts.get(k)
                if k == "samples_per_structure":
                    got_v = counts["samples_per_structure"]
                    if got_v.get("min") != v or got_v.get("max") != v:
                        diffs[k] = (got_v, v)
                elif got != v:
                    diffs[k] = (got, v)
            R.add("expected_profile", not diffs, f"differences (got, expected): {diffs}" if diffs else "matches")

        R.guard("expected_profile", profile)

    if expected is PRODUCTION_V1_EXPECTED:
        def metadata_identity():
            got = {f: sha256_file(d / f) for f in PRODUCTION_V1_METADATA_SHA256}
            diff = [f for f, h in PRODUCTION_V1_METADATA_SHA256.items() if got[f] != h]
            R.add("production_v1_metadata_identity", not diff,
                  f"differs from the published v1 metadata: {diff}" if diff else
                  "structures.csv and samples.csv are byte-identical to the published v1 metadata", sha256=got)

        R.guard("production_v1_metadata_identity", metadata_identity)

    if hash_files:
        rep["sha256"] = {f: sha256_file(d / f) for f, p in present.items() if p}
    rep["seconds"] = round(time.time() - t0, 2)
    rep["ok"] = all(c["ok"] for c in R.checks.values())
    return rep
