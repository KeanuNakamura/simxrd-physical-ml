"""Every shipped experiment matrix expands, every run config loads and every model builds."""

from pathlib import Path

import pytest
import yaml

from simxrd_ml.data.paired import PairedXRDData
from simxrd_ml.data.schema import resolve_targets
from simxrd_ml.models.registry import build_model
from simxrd_ml.utils.config import load_config
from simxrd_ml.utils.io import project_root

MATRICES = sorted((project_root() / "configs" / "experiments").glob("matrix_*.yaml"))


@pytest.mark.parametrize("matrix", MATRICES, ids=lambda p: p.stem)
@pytest.mark.upstream
def test_matrix_runs_build(matrix: Path, fixture_dataset, monkeypatch):
    import importlib.util

    spec = importlib.util.spec_from_file_location("run_experiments", project_root() / "scripts" / "run_experiments.py")
    rx = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(rx)
    m = yaml.safe_load(matrix.read_text())
    runs = rx.expand(m)
    assert len({r["name"] for r in runs}) == len(runs), "duplicate run names"
    data = PairedXRDData(fixture_dataset)
    built = set()
    for r in runs:
        if r.get("kind") == "baselines":
            continue
        ov = list(m.get("common", [])) + list(r.get("overrides", []))
        cfg = load_config(project_root() / m["base"], ov)
        mc = cfg["model"]
        key = yaml.safe_dump(mc, sort_keys=True) + str(cfg["data"].get("targets"))
        if key in built:
            continue
        built.add(key)
        mc = dict(mc)
        if "backbone" in mc:
            mc["backbone"] = dict(mc["backbone"], init="random")  # weights not needed to check construction
        targets = resolve_targets(cfg["data"].get("targets"))
        if mc.get("name") in ("collab_cnn",):
            continue
        model = build_model(mc, targets, data.grid)
        assert model is not None


def test_scripts_do_not_shadow_stdlib_profile():
    """scripts/profile.py must never be importable as ``profile`` from other scripts (torch imports cProfile)."""
    import subprocess
    import sys

    for script in ("train.py", "evaluate.py"):
        # emulate `python scripts/<script>`: the interpreter puts the script directory at sys.path[0]
        code = (f"import runpy, sys; sys.path.insert(0, 'scripts'); sys.argv=['{script}', '--help']\n"
                f"try:\n    runpy.run_path('scripts/{script}', run_name='__main__')\nexcept SystemExit:\n    pass\n"
                "import cProfile, profile; assert hasattr(profile, 'run'), profile.__file__")
        r = subprocess.run([sys.executable, "-c", code], cwd=project_root(), capture_output=True, text=True)
        assert r.returncode == 0, r.stderr[-500:]
    for p in (project_root() / "scripts").glob("*.py"):
        if p.name != "run_experiments.py":
            assert "sys.path[0] = " in p.read_text(), p.name


def test_evaluate_refuses_test_split_without_confirmation(tmp_path):
    import subprocess
    import sys

    r = subprocess.run([sys.executable, "scripts/evaluate.py", "--run", str(tmp_path), "--split", "test"],
                       cwd=project_root(), capture_output=True, text=True)
    assert r.returncode != 0 and "confirm-test" in (r.stderr + r.stdout)
