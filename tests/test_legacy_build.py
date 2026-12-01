"""Regression coverage for the separate historical YAML-to-TorchScript tool."""

import os
from pathlib import Path
import shutil
import subprocess
import sys

from ase.io import read
import pytest
import torch
import yaml

from pygas.export import representative_inputs_from_atoms
from pygas.tools.yaml_to_build import generate


ROOT = Path(__file__).resolve().parents[1]
STRUCTURE = ROOT / "aimlab-tools" / "tests" / "build" / "model.xyz"
CONFIG = Path(__file__).with_name("legacy_build.yaml")


def run(tmp_path, *arguments):
    environment = dict(os.environ)
    environment["PYTHONPATH"] = str(ROOT)
    return subprocess.run(
        [sys.executable, "-m", *arguments],
        check=True,
        capture_output=True,
        text=True,
        cwd=tmp_path,
        env=environment,
    )


@pytest.mark.parametrize("mode", ["WTMetaD", "MetaD", "AddForce"])
def test_converter_generates_and_runs_supported_legacy_yaml(tmp_path, mode):
    config = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
    config["meta"]["model_type"] = mode
    if mode == "MetaD":
        config["modules"]["gaussian"]["type"] = "MetaDGaussianBias"
        config["pipeline"][-2]["args"].remove("bias_traj")
    elif mode == "AddForce":
        config["modules"] = {}
        config["pipeline"] = [{"return": "torch.zeros_like(pos), torch.zeros_like(cell)"}]
    path = tmp_path / "legacy.yaml"
    path.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
    shutil.copyfile(STRUCTURE, tmp_path / "model.xyz")
    stdout = run(tmp_path, "pygas.tools.yaml_to_build", str(path)).stdout
    assert "from pygas.base import *" in stdout
    assert not (tmp_path / "legacy.pt").exists()

    run(tmp_path, "tools.yaml_to_build", str(path), "-o", "build.py", "--run")
    model = torch.jit.load(str(tmp_path / "legacy.pt"))
    atoms = read(STRUCTURE)
    inputs = representative_inputs_from_atoms(model, atoms, route="bias", neighbor_rc=2.5, device="cpu")
    if mode != "AddForce":
        inputs["saved_cv_nums"].fill_(2)
        inputs["cv_traj"].fill_(1.0)
    output = model(inputs)
    assert output["cv_now"].shape == (1,)
    assert output["forces"].shape == (len(atoms), 3)
    assert output["virial"].shape == (9,)
    for name in ("cv_now", "forces", "virial", "bias"):
        assert torch.isfinite(output[name]).all()


@pytest.mark.parametrize("mode", ["MetaDObs", "MetaCell"])
def test_converter_reports_removed_legacy_model_types(mode):
    config = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
    config["meta"]["model_type"] = mode
    with pytest.raises(ValueError, match="has no current procedure"):
        generate(config)


def test_historical_template_accepts_an_explicit_structure(tmp_path):
    run(tmp_path, "pygas.tools.generated_build_pt", str(STRUCTURE))
    assert (tmp_path / "generated-model.pt").is_file()
