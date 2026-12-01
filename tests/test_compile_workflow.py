"""Compile graphs through the user-facing API with independent numerical checks."""
from __future__ import annotations

import copy
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
import torch
import yaml
from ase import Atoms
from ase.io import write

from base.artifact import ArtifactRunner


ROOT = Path(__file__).resolve().parents[1]


def _compiler():
    from tools import compile_workflow

    return compile_workflow


def _graph(*, dependency: bool = False) -> dict:
    nodes = [
        {"id": "input", "kind": "input", "position": {"x": 25, "y": 40}},
        {
            "id": "neighbor", "kind": "neighbor", "class_name": "PCVectorLB",
            "alias": "neighbor", "params": {"internal_dtype": "None"},
        },
        {
            "id": "switch", "kind": "switch", "class_name": "LessThanCubic",
            "alias": "switch", "params": {
                "d0": "float(np.loadtxt('deps/cutoffs.txt')[0])" if dependency else "0.8",
                "dmax": "float(np.loadtxt('deps/cutoffs.txt')[1])" if dependency else "1.4",
            },
        },
        {
            "id": "cv", "kind": "cv", "class_name": "CoordNum",
            "alias": "coordnum", "params": {"internal_dtype": "None"},
        },
        {"id": "reduce", "kind": "reduce", "params": {"operation": "mean"}},
        {"id": "collect", "kind": "collect"},
        {"id": "output", "kind": "output", "position": {"x": 925, "y": 185}},
    ]
    connections = [
        ("input", "pos", "neighbor", "pos"),
        ("input", "cell", "neighbor", "cell"),
        ("input", "side_array", "neighbor", "side_array"),
        ("neighbor", "pcvector", "cv", "pcvector"),
        ("neighbor", "side_array", "cv", "side_array"),
        ("switch", "switch", "cv", "switch_func"),
        ("cv", "value", "reduce", "value"),
        ("reduce", "value", "collect", "value"),
        ("collect", "cv", "output", "cv"),
    ]
    settings = {
        "class_name": "PortableCoordination",
        # A transferred graph must not use the exporting workstation's inputs.
        "atoms_path": "/unavailable/original/model.xyz",
        "pt_path": "/unavailable/original/old-model.pt",
        "dtype_expr": "torch.double",
        "device_expr": "torch.device('cpu')",
        "cv_internal_dtype_expr": "None",
        "cutoff": 2.5,
        "max_neighbors": 4,
        "max_cv_nums": 6,
        "artifact_formats": ["torchscript"],
        "deployment_backend": "torchscript",
    }
    if dependency:
        settings["dependencies"] = ["deps/cutoffs.txt"]
    return {
        "version": 2, "mode": "cvonly", "settings": settings,
        "nodes": nodes,
        "edges": [
            {"id": f"edge-{i}", "source": {"node": a, "port": b},
             "target": {"node": c, "port": d}}
            for i, (a, b, c, d) in enumerate(connections)
        ],
    }


def _write_graph(path: Path, graph: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(graph, sort_keys=False), encoding="utf-8")


def _write_inputs(directory: Path, distance: float = 1.0) -> tuple[Path, Path]:
    directory.mkdir(parents=True, exist_ok=True)
    structure = directory / "model.xyz"
    atoms = Atoms(
        "H2", positions=[[4.5, 5.0, 5.0], [4.5 + distance, 5.0, 5.0]],
        cell=[10.0, 10.0, 10.0], pbc=True,
    )
    write(structure, atoms, format="extxyz")
    config = directory / "GAScfg.yaml"
    config.write_text(
        "n_atoms: 2\ncv_size: 1\nneighbor_rc: 2.5\nmax_neighbors: 4\n"
        "max_cv_nums: 6\ncv_log_interval: 1\ncv_storage_interval: 2\n",
        encoding="utf-8",
    )
    return structure, config


def _case(tmp_path: Path, *, dependency: bool = False):
    workflow = tmp_path / "design with spaces" / "workflow.yaml"
    graph = _graph(dependency=dependency)
    _write_graph(workflow, graph)
    inputs = tmp_path / "run with spaces"
    structure, config = _write_inputs(inputs)
    if dependency:
        dep = workflow.parent / "deps" / "cutoffs.txt"
        dep.parent.mkdir()
        dep.write_text("0.8 1.4\n", encoding="utf-8")
    return workflow, graph, inputs, structure, config


def _public_files(pt: Path) -> list[Path]:
    return [pt, pt.with_suffix(".manifest.json"), pt.with_suffix(".build.py"),
            pt.with_suffix(".compile.json")]


def _snapshot(paths) -> dict[Path, bytes]:
    return {path: path.read_bytes() for path in paths}


def _assert_inputs_unchanged(before: dict[Path, bytes]) -> None:
    assert _snapshot(before) == before


def _assert_model_oracle(pt: Path, distance: float = 1.0) -> None:
    inputs = {
        "positions": torch.tensor(
            [[4.5, 5.0, 5.0], [4.5 + distance, 5.0, 5.0]], dtype=torch.double
        ),
        "cell": torch.eye(3, dtype=torch.double) * 10.0,
        "side_array": torch.tensor([[0, 1], [1, 0]], dtype=torch.long),
        "cv_traj": torch.zeros((6, 1), dtype=torch.double),
        "bias_traj": torch.zeros(6, dtype=torch.double),
        "saved_cv_nums": torch.tensor(0, dtype=torch.int32),
    }
    outputs = ArtifactRunner(pt)(inputs)
    # Two atoms each have one neighbour. The cubic switch is an explicit oracle.
    ratio = min(1.0, max(0.0, (distance - 0.8) / (1.4 - 0.8)))
    expected = (2 * ratio + 1) * (ratio - 1) ** 2
    torch.testing.assert_close(
        outputs["cv_now"], torch.tensor([expected], dtype=torch.double),
        rtol=1e-12, atol=1e-12,
    )
    assert outputs["bias"].numel() == 1 and torch.count_nonzero(outputs["bias"]) == 0
    assert outputs["forces"].shape == (2, 3) and torch.count_nonzero(outputs["forces"]) == 0
    assert outputs["virial"].shape == (9,) and torch.count_nonzero(outputs["virial"]) == 0
    for key in ("cv_now", "bias", "forces", "virial"):
        assert outputs[key].dtype == torch.double
        assert torch.isfinite(outputs[key]).all()


def test_compile_default_inputs_use_cwd_and_dependencies_use_yaml_directory(tmp_path, monkeypatch):
    workflow, graph, cwd, model, cfg = _case(tmp_path, dependency=True)
    dep = workflow.parent / "deps" / "cutoffs.txt"
    before = _snapshot([workflow, model, cfg, dep])
    monkeypatch.chdir(cwd)
    result = _compiler().compile_workflow(workflow)
    assert isinstance(result, dict)
    pt = cwd / "GASCVModel.pt"
    assert all(path.is_file() for path in _public_files(pt))
    _assert_model_oracle(pt)
    manifest = json.loads(pt.with_suffix(".manifest.json").read_text(encoding="utf-8"))
    assert manifest["route"] == "cvonly"
    assert manifest["n_atoms"] == 2 and manifest["cv_size"] == 1
    assert manifest["neighbor_rc"] == 2.5 and manifest["max_cv_nums"] == 6
    assert manifest["artifacts"]["torchscript"]["path"] == pt.name
    assert manifest["artifacts"]["torchscript"]["sha256"] == hashlib.sha256(pt.read_bytes()).hexdigest()
    report = json.loads(pt.with_suffix(".compile.json").read_text(encoding="utf-8"))
    assert hashlib.sha256(dep.read_bytes()).hexdigest() in json.dumps(report)
    assert yaml.safe_load(workflow.read_text(encoding="utf-8")) == graph
    _assert_inputs_unchanged(before)
    assert not (cwd / "run.in").exists()


def test_same_transferred_graph_uses_each_callers_structure(tmp_path, monkeypatch):
    workflow, _, first, _, _ = _case(tmp_path)
    second = tmp_path / "second node"
    _write_inputs(second, distance=1.2)
    original = workflow.read_bytes()
    for cwd, distance in ((first, 1.0), (second, 1.2)):
        monkeypatch.chdir(cwd)
        _compiler().compile_workflow(workflow, pt="custom.pt")
        _assert_model_oracle(cwd / "custom.pt", distance)
    assert workflow.read_bytes() == original


def test_compile_cli_explicit_paths_and_output_are_relative_to_caller(tmp_path):
    workflow, _, cwd, model, cfg = _case(tmp_path)
    caller = tmp_path / "batch node"
    caller.mkdir()
    before = _snapshot([workflow, model, cfg])
    env = dict(os.environ)
    env["PYTHONPATH"] = str(ROOT) + os.pathsep + env.get("PYTHONPATH", "")
    result = subprocess.run(
        [sys.executable, "-m", "entrypoints.cli", "compile", str(workflow),
         "-m", "../run with spaces/model.xyz", "-c", "../run with spaces/GAScfg.yaml",
         "--pt", "models/chosen name.pt", "--device", "cpu"],
        cwd=caller, env=env, text=True, capture_output=True,
    )
    assert result.returncode == 0, result.stdout + "\n" + result.stderr
    assert isinstance(json.loads(result.stdout), dict)
    pt = caller / "models" / "chosen name.pt"
    _assert_model_oracle(pt)
    assert all(path.is_file() for path in _public_files(pt))
    _assert_inputs_unchanged(before)


@pytest.mark.parametrize(
    ("field", "value"),
    [("n_atoms", 3), ("cv_size", 2), ("neighbor_rc", 2.0),
     ("max_neighbors", 3), ("max_cv_nums", 5), ("max_neighbors", 0), ("max_cv_nums", 0)],
)
def test_config_mismatch_fails_without_rewriting_inputs_or_publishing(tmp_path, monkeypatch, field, value):
    workflow, _, cwd, model, cfg = _case(tmp_path)
    config = yaml.safe_load(cfg.read_text(encoding="utf-8"))
    config[field] = value
    cfg.write_text(yaml.safe_dump(config), encoding="utf-8")
    before = _snapshot([workflow, model, cfg])
    monkeypatch.chdir(cwd)
    with pytest.raises(ValueError):
        _compiler().compile_workflow(workflow, pt="rejected.pt")
    assert not any(path.exists() for path in _public_files(cwd / "rejected.pt"))
    _assert_inputs_unchanged(before)


@pytest.mark.parametrize("field", ["n_atoms", "cv_size", "neighbor_rc", "max_neighbors", "max_cv_nums"])
def test_required_config_field_cannot_be_invented(tmp_path, monkeypatch, field):
    workflow, _, cwd, _, cfg = _case(tmp_path)
    config = yaml.safe_load(cfg.read_text(encoding="utf-8"))
    del config[field]
    cfg.write_text(yaml.safe_dump(config), encoding="utf-8")
    before = _snapshot([workflow, cfg])
    monkeypatch.chdir(cwd)
    with pytest.raises(ValueError, match=field):
        _compiler().compile_workflow(workflow, pt="missing-field.pt")
    assert not any(path.exists() for path in _public_files(cwd / "missing-field.pt"))
    _assert_inputs_unchanged(before)


@pytest.mark.parametrize("suffix", [".pt", ".manifest.json", ".build.py", ".compile.json"])
def test_compile_refuses_each_preexisting_public_output(tmp_path, monkeypatch, suffix):
    workflow, _, cwd, _, _ = _case(tmp_path)
    reserved = cwd / ("reserved" + suffix)
    reserved.write_bytes(b"user-owned output")
    monkeypatch.chdir(cwd)
    with pytest.raises(FileExistsError):
        _compiler().compile_workflow(workflow, pt="reserved.pt")
    assert reserved.read_bytes() == b"user-owned output"
    assert [path for path in _public_files(cwd / "reserved.pt") if path.exists()] == [reserved]


def test_failed_export_self_check_preserves_preexisting_bundle(tmp_path, monkeypatch):
    workflow, graph, cwd, _, _ = _case(tmp_path)
    monkeypatch.chdir(cwd)
    compiler = _compiler()
    compiler.compile_workflow(workflow, pt="preserved.pt")
    outputs = _public_files(cwd / "preserved.pt")
    before = _snapshot(outputs)
    broken = copy.deepcopy(graph)
    next(node for node in broken["nodes"] if node["id"] == "switch")["params"]["d0"] = "float('nan')"
    _write_graph(workflow, broken)
    with pytest.raises((ValueError, RuntimeError)):
        compiler.compile_workflow(workflow, pt="preserved.pt", overwrite=True)
    assert _snapshot(outputs) == before
    _assert_model_oracle(cwd / "preserved.pt")


def test_missing_declared_dependency_is_rejected_before_publication(tmp_path, monkeypatch):
    workflow, _, cwd, _, _ = _case(tmp_path, dependency=True)
    dependency = workflow.parent / "deps" / "cutoffs.txt"
    dependency.unlink()
    monkeypatch.chdir(cwd)
    with pytest.raises(FileNotFoundError):
        _compiler().compile_workflow(workflow, pt="missing-dependency.pt")
    assert not any(path.exists() for path in _public_files(cwd / "missing-dependency.pt"))


@pytest.mark.parametrize("dtype", ["torch.float", "torch.float32"])
def test_compile_rejects_non_double_external_abi(tmp_path, monkeypatch, dtype):
    workflow, graph, cwd, _, _ = _case(tmp_path)
    graph["settings"]["dtype_expr"] = dtype
    _write_graph(workflow, graph)
    monkeypatch.chdir(cwd)
    with pytest.raises(ValueError, match="double|float64"):
        _compiler().compile_workflow(workflow, pt="wrong-dtype.pt")
    assert not any(path.exists() for path in _public_files(cwd / "wrong-dtype.pt"))


def test_pt2_cpu_preflight_has_no_torchscript_fallback(tmp_path, monkeypatch):
    workflow, _, cwd, _, _ = _case(tmp_path)
    monkeypatch.chdir(cwd)
    with pytest.raises((ValueError, RuntimeError), match="CUDA|cuda"):
        _compiler().compile_workflow(workflow, pt="portable.pt", pt2="compiled.pt2", device="cpu")
    assert not any(path.exists() for path in _public_files(cwd / "portable.pt"))
    assert not any(path.exists() for path in _public_files(cwd / "compiled.pt2"))


def test_aoti_preflight_rejects_unavailable_cuda(monkeypatch):
    compiler = _compiler()
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(torch, "__version__", "2.13.0+cu129")
    monkeypatch.setattr(compiler.platform, "system", lambda: "Linux")
    with pytest.raises((ValueError, RuntimeError), match="CUDA|cuda"):
        compiler.preflight_aoti("cuda")


def test_aoti_preflight_rejects_wrong_torch_without_fallback(monkeypatch):
    compiler = _compiler()
    monkeypatch.setattr(torch, "__version__", "2.12.0+cu129")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(compiler.platform, "system", lambda: "Linux")
    with pytest.raises(RuntimeError, match="2.13.0"):
        compiler.preflight_aoti("cuda")


def test_legacy_example_history_size_does_not_override_deployment_capacity(tmp_path, monkeypatch):
    workflow, graph, cwd, _, _ = _case(tmp_path)
    del graph["settings"]["max_cv_nums"]
    graph["version"] = 1
    graph["settings"]["history_size"] = 2
    _write_graph(workflow, graph)
    before = workflow.read_bytes()
    monkeypatch.chdir(cwd)
    _compiler().compile_workflow(workflow, pt="legacy.pt")
    pt = cwd / "legacy.pt"
    _assert_model_oracle(pt)
    manifest = json.loads(pt.with_suffix(".manifest.json").read_text(encoding="utf-8"))
    assert manifest["max_cv_nums"] == 6
    assert workflow.read_bytes() == before


@pytest.mark.parametrize("class_name", ["PortableCoordination", "device", "CoordNum"])
def test_saved_static_source_rebuilds_relative_dependencies_from_another_cwd(tmp_path, monkeypatch, class_name):
    from pygas import build_model

    workflow, graph, cwd, model, cfg = _case(tmp_path, dependency=True)
    graph["settings"]["class_name"] = class_name
    _write_graph(workflow, graph)
    dependency = workflow.parent / "deps" / "cutoffs.txt"
    before = _snapshot([workflow, model, cfg, dependency])
    monkeypatch.chdir(cwd)
    live = build_model(workflow, atoms=model)
    effective_name = type(live).__name__
    _compiler().compile_workflow(workflow, pt="rebuilt.pt")
    pt = cwd / "rebuilt.pt"
    source = pt.with_suffix(".build.py")
    frozen_source = source.read_bytes()
    assert f"class {effective_name}(CVOnlyProcedure):" in frozen_source.decode("utf-8")
    env = dict(os.environ)
    env["PYTHONPATH"] = str(ROOT) + os.pathsep + env.get("PYTHONPATH", "")
    result = subprocess.run(
        [sys.executable, str(source), "--overwrite"], cwd=tmp_path,
        env=env, text=True, capture_output=True,
    )
    assert result.returncode == 0, result.stdout + "\n" + result.stderr
    report = json.loads(result.stdout)
    assert report["selfchecks"]["torchscript"]["saved_reload_selfcheck"] == "passed"
    assert source.read_bytes() == frozen_source
    _assert_model_oracle(pt)
    _assert_inputs_unchanged(before)


def test_aoti_preflight_rejects_cpu_explicitly(monkeypatch):
    compiler = _compiler()
    monkeypatch.setattr(torch, "__version__", "2.13.0+cu129")
    monkeypatch.setattr(compiler.platform, "system", lambda: "Linux")
    with pytest.raises(RuntimeError, match="CUDA|cuda"):
        compiler.preflight_aoti("cpu")


def test_aoti_preflight_rejects_non_linux_host(monkeypatch):
    compiler = _compiler()
    monkeypatch.setattr(compiler.platform, "system", lambda: "Windows")
    with pytest.raises(RuntimeError, match="Linux|WSL"):
        compiler.preflight_aoti("cuda")


def test_aoti_preflight_rejects_mismatched_nvcc(tmp_path, monkeypatch):
    compiler = _compiler()
    nvcc = tmp_path / "bin" / "nvcc"
    nvcc.parent.mkdir()
    nvcc.write_bytes(b"preflight fixture; never executed")
    monkeypatch.setenv("CUDA_HOME", str(tmp_path))
    monkeypatch.setattr(torch, "__version__", "2.13.0+cu129")
    monkeypatch.setattr(torch.version, "cuda", "12.9")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(compiler.platform, "system", lambda: "Linux")

    def old_toolkit(command, **kwargs):
        assert command == [str(nvcc), "--version"]
        return subprocess.CompletedProcess(
            command, 0, stdout="Cuda compilation tools, release 11.8, V11.8.89", stderr=""
        )

    monkeypatch.setattr(compiler.subprocess, "run", old_toolkit)
    with pytest.raises(RuntimeError, match="toolkit|CUDA"):
        compiler.preflight_aoti("cuda")


@pytest.mark.parametrize("flag", ["pt", "pt2"])
def test_output_extensions_are_not_silently_changed(tmp_path, monkeypatch, flag):
    workflow, _, cwd, _, _ = _case(tmp_path)
    monkeypatch.chdir(cwd)
    filename = "wrong.pt2" if flag == "pt" else "wrong.pt"
    with pytest.raises(ValueError, match="must end"):
        _compiler().compile_workflow(workflow, **{flag: filename})
    assert not any(path.exists() for path in _public_files(cwd / filename))


def test_output_cannot_replace_a_read_only_config_input(tmp_path, monkeypatch):
    workflow, _, cwd, _, cfg = _case(tmp_path)
    named_like_output = cwd / "input-config.pt"
    named_like_output.write_bytes(cfg.read_bytes())
    before = named_like_output.read_bytes()
    monkeypatch.chdir(cwd)
    with pytest.raises(ValueError, match="overwrite an input"):
        _compiler().compile_workflow(
            workflow, config=named_like_output, pt=named_like_output, overwrite=True
        )
    assert named_like_output.read_bytes() == before


def test_publication_write_failure_restores_old_files_and_removes_new_files(tmp_path, monkeypatch):
    compiler = _compiler()
    stage = tmp_path / "stage"
    published = tmp_path / "published"
    stage.mkdir()
    published.mkdir()
    files = {}
    originals = {}
    for index in range(3):
        source = stage / f"new-{index}"
        target = published / f"artifact-{index}"
        source.write_bytes(f"new payload {index}".encode())
        files[source] = target
        if index != 1:
            target.write_bytes(f"original payload {index}".encode())
            originals[target] = target.read_bytes()
    replace = compiler.os.replace
    calls = 0

    def fail_third_write(source, destination):
        nonlocal calls
        calls += 1
        if calls == 3:
            raise PermissionError("injected publication failure")
        return replace(source, destination)

    monkeypatch.setattr(compiler.os, "replace", fail_third_write)
    with pytest.raises(PermissionError, match="injected publication failure"):
        compiler._publish(files, overwrite=True)
    assert _snapshot(originals) == originals
    assert not (published / "artifact-1").exists()
    assert set(published.iterdir()) == set(originals)


def _opes_case(tmp_path: Path):
    workflow, graph, cwd, model, cfg = _case(tmp_path)
    graph["mode"] = "opes"
    graph["settings"]["max_cv_nums"] = 1
    graph["settings"]["opes"] = {
        "mode": "METAD", "temperature": 300.0, "barrier": 0.2,
        "bias_factor": 8.0, "pace": 1, "sigma": [0.1],
        "fixed_sigma": True, "compression_threshold": 1.0,
        "periodic_min": [0.0], "periodic_max": [0.0],
    }
    _write_graph(workflow, graph)
    config = yaml.safe_load(cfg.read_text(encoding="utf-8"))
    config.update(max_cv_nums=1, opes_max_kernels=8)
    cfg.write_text(yaml.safe_dump(config), encoding="utf-8")
    return workflow, cwd, model, cfg


def test_compile_opes_pt_uses_independent_kernel_state_with_history_capacity_one(tmp_path, monkeypatch):
    workflow, cwd, model, cfg = _opes_case(tmp_path)
    before = _snapshot([workflow, model, cfg])
    monkeypatch.chdir(cwd)
    report = _compiler().compile_workflow(workflow, pt="opes.pt", device="cpu")
    assert report["selfchecks"]["torchscript"]["saved_reload_selfcheck"] == "passed"
    assert report["config"]["max_cv_nums"] == 1
    assert report["config"]["opes_max_kernels"] == 8
    pt = cwd / "opes.pt"
    manifest = json.loads(pt.with_suffix(".manifest.json").read_text(encoding="utf-8"))
    assert manifest["route"] == "opes"
    assert manifest["opes_kernel_capacity"] == 8
    assert manifest["max_cv_nums"] is None
    assert {"cv_traj", "bias_traj", "saved_cv_nums"}.isdisjoint(manifest["abi"]["input_names"])
    runner = ArtifactRunner(pt)
    inputs = dict(runner.model.initialize_state(8))
    inputs.update(
        positions=torch.tensor([[4.5, 5.0, 5.0], [5.5, 5.0, 5.0]], dtype=torch.double),
        cell=torch.eye(3, dtype=torch.double) * 10.0,
        side_array=torch.tensor([[0, 1], [1, 0]], dtype=torch.long),
        opes_step=torch.tensor(0, dtype=torch.int64),
    )
    outputs = runner(inputs)
    torch.testing.assert_close(
        outputs["cv_now"], torch.tensor([20.0 / 27.0], dtype=torch.double),
        rtol=1e-12, atol=1e-12,
    )
    assert outputs["bias"].item() == pytest.approx(-0.2, abs=1e-12)
    assert outputs["opes_kernel_centers"].shape == (8, 1)
    assert outputs["opes_state_scalars"].shape == (14,)
    assert outputs["opes_nker"].item() == 0
    assert outputs["opes_deposited"].item() == 0
    assert outputs["forces"].shape == (2, 3) and torch.count_nonzero(outputs["forces"]) == 0
    assert outputs["virial"].shape == (9,) and torch.count_nonzero(outputs["virial"]) == 0
    _assert_inputs_unchanged(before)


def test_opes_pt2_history_capacity_one_reaches_preflight_without_compilation(tmp_path, monkeypatch):
    workflow, cwd, _, _ = _opes_case(tmp_path)
    compiler = _compiler()
    devices = []

    def stop_at_preflight(device):
        devices.append(device)
        raise RuntimeError("preflight probe stopped before compilation")

    monkeypatch.setattr(compiler, "preflight_aoti", stop_at_preflight)
    monkeypatch.chdir(cwd)
    with pytest.raises(RuntimeError, match="preflight probe stopped"):
        compiler.compile_workflow(workflow, pt2="opes.pt2")
    assert devices == ["cuda"]
    assert not any(path.exists() for path in _public_files(cwd / "opes.pt2"))
    assert not (cwd / "opes.pt").exists()


def test_v2_history_size_only_declaration_must_match_config_capacity(tmp_path, monkeypatch):
    workflow, graph, cwd, _, cfg = _case(tmp_path)
    del graph["settings"]["max_cv_nums"]
    graph["settings"]["history_size"] = 2
    _write_graph(workflow, graph)
    before = _snapshot([workflow, cfg])
    monkeypatch.chdir(cwd)
    with pytest.raises(ValueError, match="history_size|capacity|GAScfg"):
        _compiler().compile_workflow(workflow, pt="conflicting-history.pt")
    assert not any(path.exists() for path in _public_files(cwd / "conflicting-history.pt"))
    _assert_inputs_unchanged(before)


def test_dynamic_envsim_reference_requires_declared_dependency_before_construction(tmp_path, monkeypatch):
    workflow, graph, cwd, _, cfg = _case(tmp_path)
    reference = workflow.parent / "reference.xyz"
    reference.write_text("Existing file is intentionally not an EnvSim center dataset.\n", encoding="utf-8")
    cv = next(node for node in graph["nodes"] if node["id"] == "cv")
    cv["class_name"] = "EnvSim"
    cv["params"] = {"ref_path": "str(Path('reference.xyz'))", "internal_dtype": "None"}
    _write_graph(workflow, graph)
    before = _snapshot([workflow, cfg, reference])
    monkeypatch.chdir(cwd)
    with pytest.raises(ValueError, match="dependencies"):
        _compiler().compile_workflow(workflow, pt="dynamic-reference.pt")
    assert not any(path.exists() for path in _public_files(cwd / "dynamic-reference.pt"))
    _assert_inputs_unchanged(before)


def test_saved_source_rejects_changed_frozen_implementation_without_touching_repo(tmp_path, monkeypatch):
    workflow, _, cwd, _, _ = _case(tmp_path)
    compiler = _compiler()
    implementation = tmp_path / "temporary-implementation.py"
    implementation.write_text("IMPLEMENTATION_VERSION = 1\n", encoding="utf-8")
    source_hash = hashlib.sha256(implementation.read_bytes()).hexdigest()
    original_sources = compiler._sources

    def sources_with_temporary_implementation(*args, **kwargs):
        sources = original_sources(*args, **kwargs)
        sources["pygas_test_implementation"] = {
            "path": str(implementation), "sha256": source_hash,
        }
        return sources

    monkeypatch.setattr(compiler, "_sources", sources_with_temporary_implementation)
    monkeypatch.chdir(cwd)
    report = compiler.compile_workflow(workflow, pt="frozen-code.pt")
    frozen_paths = {
        Path(entry["path"]).resolve()
        for name, entry in report["sources"].items() if name.startswith("pygas_")
    }
    assert ROOT / "pygas" / "tools" / "compile_workflow.py" in frozen_paths
    assert ROOT / "pygas" / "tools" / "graph_workflow.py" in frozen_paths
    assert set((ROOT / "pygas" / "base").glob("*.py")).issubset(frozen_paths)
    pt = cwd / "frozen-code.pt"
    before = _snapshot(_public_files(pt))
    implementation.write_text("IMPLEMENTATION_VERSION = 2\n", encoding="utf-8")
    env = dict(os.environ)
    env["PYTHONPATH"] = str(ROOT) + os.pathsep + env.get("PYTHONPATH", "")
    result = subprocess.run(
        [sys.executable, str(pt.with_suffix(".build.py")), "--overwrite"],
        cwd=cwd, env=env, text=True, capture_output=True,
    )
    assert result.returncode != 0
    assert "pygas_test_implementation input changed" in result.stdout + result.stderr
    assert _snapshot(before) == before
