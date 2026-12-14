"""Target specifications: CSV column, physical unit, model-space scale, output constraint and valid range.

Model space = physical value × ``scale`` (strain_rms: ×100, the collaborator's convention). Every prediction
file and report is written in physical units. Missing labels (absent column, NaN, ``<column>_mask`` False)
are masked in the loss and the metrics, never imputed. Values outside ``valid_range`` raise an error, which
catches unit mistakes (e.g. percent instead of a fraction).

YAML forms accepted by ``resolve_targets``::

    targets: [strain_rms]                                         # registered name
    targets: [{name: strain_rms, scale: 100, loss: mse}, strain_a] # override fields of a registered target
    targets: [{name: crystallite_size_nm, column: size_nm, scale: 0.01, constraint: nonnegative}]
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass, field

CONSTRAINTS = ("nonnegative", "unconstrained")


@dataclass(frozen=True)
class TargetSpec:
    name: str
    column: str | None = None  # CSV column in samples.csv (default: name)
    unit: str = ""  # documentation only
    scale: float = 1.0  # model space = physical × scale
    constraint: str = "unconstrained"  # nonnegative → softplus output
    valid_range: tuple[float, float] | None = None  # inclusive; violations raise ValueError
    loss: str | None = None  # per-target loss in multi-target training (None = training.loss)
    weight: float = 1.0  # per-target loss weight
    description: str = field(default="", compare=False)

    def __post_init__(self) -> None:
        if not self.name:
            raise ValueError("TargetSpec needs a name")
        if self.column is None:
            object.__setattr__(self, "column", self.name)
        if self.constraint not in CONSTRAINTS:
            raise ValueError(f"Target {self.name}: constraint must be one of {CONSTRAINTS}, got {self.constraint!r}")
        object.__setattr__(self, "scale", float(self.scale))
        object.__setattr__(self, "weight", float(self.weight))
        if not (self.scale > 0):
            raise ValueError(f"Target {self.name}: scale must be > 0, got {self.scale}")
        if self.weight < 0:
            raise ValueError(f"Target {self.name}: weight must be >= 0, got {self.weight}")
        if self.valid_range is not None:
            lo, hi = (float(v) for v in self.valid_range)
            if not lo <= hi:
                raise ValueError(f"Target {self.name}: invalid valid_range {self.valid_range}")
            object.__setattr__(self, "valid_range", (lo, hi))

    def to_dict(self) -> dict:
        d = dataclasses.asdict(self)
        if d["valid_range"] is not None:
            d["valid_range"] = list(d["valid_range"])
        return d


def _strain(name: str, desc: str, constraint: str = "unconstrained", lim: float = 0.2) -> TargetSpec:
    lo = 0.0 if constraint == "nonnegative" else -lim
    return TargetSpec(name, unit="dimensionless", scale=100.0, constraint=constraint, valid_range=(lo, lim),
                      description=desc)


KNOWN_TARGETS: dict[str, TargetSpec] = {
    "strain_rms": _strain("strain_rms", "sqrt(mean(strain_a², strain_b², strain_c²)) (lattice-axis RMS strain)",
                          "nonnegative"),
    "strain_a": _strain("strain_a", "|a1|/|a0| - 1"),
    "strain_b": _strain("strain_b", "|b1|/|b0| - 1"),
    "strain_c": _strain("strain_c", "|c1|/|c0| - 1"),
    "hydrostatic_strain": _strain("hydrostatic_strain", "(V1/V0)^(1/3) - 1"),
    # Derived from strain_a/b/c when the sample table has them (data/paired.py): strain_rms² = mean² + dev².
    # The mean depends on the reference lattice scale; the deviation (anisotropy) does not.
    "strain_mean": _strain("strain_mean", "mean(strain_a, strain_b, strain_c): isotropic part of the axis strains"),
    "strain_dev": _strain("strain_dev", "population std of (strain_a, strain_b, strain_c): anisotropic part",
                          "nonnegative"),
    **{f"strain_{k}": _strain(f"strain_{k}", f"{d} of (strain_a, strain_b, strain_c); independent of axis labelling")
       for k, d in (("min", "smallest"), ("mid", "median"), ("max", "largest"))},
    **{f"delta_{a}": TargetSpec(f"delta_{a}", unit="deg", scale=1.0, valid_range=(-60.0, 60.0),
                                description=f"change of the cell angle {a} (degrees)")
       for a in ("alpha", "beta", "gamma")},
    **{f"dratio_{a}": TargetSpec(f"dratio_{a}", unit="dimensionless", scale=1000.0, valid_range=(-0.1, 0.1),
                                 description=f"deformed/initial ratio of the cell angle {a}, minus 1 (Production DB v2)")
       for a in ("alpha", "beta", "gamma")},
    **{f"gl_{c}": _strain(f"gl_{c}", f"Green–Lagrange tensor component {c}, canonical lattice frame", lim=0.5)
       for c in ("xx", "yy", "zz", "yz", "xz", "xy")},
    "crystallite_size_nm": TargetSpec("crystallite_size_nm", unit="nm", scale=0.01, constraint="nonnegative",
                                      valid_range=(0.0, 1.0e5), description="Scherrer crystallite size"),
    "microstrain": TargetSpec("microstrain", unit="dimensionless", scale=1000.0, constraint="nonnegative",
                              valid_range=(0.0, 0.1), description="inhomogeneous strain (tan θ peak broadening)"),
}

DEFAULT_TARGETS = ("strain_rms",)


def resolve_targets(spec=None) -> list[TargetSpec]:
    """Names, dicts or TargetSpec instances → list of TargetSpec (default: [strain_rms])."""
    if spec is None:
        spec = list(DEFAULT_TARGETS)
    if isinstance(spec, (str, dict, TargetSpec)):
        spec = [spec]
    out: list[TargetSpec] = []
    for item in spec:
        if isinstance(item, TargetSpec):
            t = item
        elif isinstance(item, str):
            if item not in KNOWN_TARGETS:
                raise KeyError(f"Unknown target '{item}'. Registered: {sorted(KNOWN_TARGETS)}; "
                               "declare new targets as a dict with name/column/unit/scale/constraint/valid_range")
            t = KNOWN_TARGETS[item]
        elif isinstance(item, dict):
            item = dict(item)
            if "name" not in item:
                raise ValueError(f"Target dict needs a 'name': {item}")
            unknown = set(item) - {f.name for f in dataclasses.fields(TargetSpec)}
            if unknown:
                raise ValueError(f"Unknown target fields {sorted(unknown)} in {item}")
            if item.get("valid_range") is not None:
                item["valid_range"] = tuple(item["valid_range"])
            base = KNOWN_TARGETS.get(item["name"])
            if base is not None:
                if "column" not in item and base.column != base.name:
                    item["column"] = base.column
                t = dataclasses.replace(base, **item)
            else:
                t = TargetSpec(**item)
        else:
            raise TypeError(f"Cannot interpret target spec {item!r}")
        out.append(t)
    names = [t.name for t in out]
    if len(set(names)) != len(names):
        raise ValueError(f"Duplicate target names: {names}")
    if not out:
        raise ValueError("At least one target is required")
    return out
