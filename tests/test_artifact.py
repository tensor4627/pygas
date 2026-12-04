from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch

from pygas.base.artifact import (
    BIAS_INPUTS,
    ArtifactRunner,
    _active_history_inputs,
    _aoti_compile_configs,
    _capture_bias_joint,
    _ensure_aoti_state_contract,
    make_export_adapter,
    audit_unregistered_tensors,
    export_model_bundle,
)
from pygas.base.bias import (
    MetaDGaussianCutoffBias,
    MetaDGaussianGridBias,
    MetaDGaussianNeighborListBias,
    WTMetaDGaussianBias,
    WTMetaDGaussianCachedHistoryBias,
    WTMetaDGaussianCachedWeightsBias,
    WTMetaDGaussianCutoffBias,
    WTMetaDGaussianGridBias,
    WTMetaDGaussianNeighborListBias,
)
from pygas.base.analysis import WTMetaDReweighting
from pygas.base.combine import MetaDProcedure, TorchPathSampling, WTMetaDProcedure


class CartesianWTMetaD(WTMetaDProcedure):
    def __init__(self):
        super().__init__()
        self.cv_dim = 1
        self.metad = WTMetaDGaussianBias(
            sigma=torch.tensor([0.25], dtype=torch.double),
            weight=torch.tensor([0.1], dtype=torch.double),
            scale=torch.tensor([1.0], dtype=torch.double),
            temp=300.0,
            bias_factor=10.0,
        )

    def _cal_bias(self, pos, cell, side_array, cv_traj, bias_traj):
        del side_array
        cv = (pos[0, 0] + 0.1 * cell[0, 0]).reshape(1)
        return self.metad(cv, cv_traj, bias_traj), cv.detach()


class PositionOnlyBias(MetaDProcedure):
    def __init__(self):
        super().__init__()
        self.cv_dim = 1

    def _cal_bias(self, pos, cell, side_array, cv_traj):
        del cell, side_array, cv_traj
        cv = pos[0, 0].reshape(1)
        return cv.square().sum(), cv.detach()


class MinimalMonitor(TorchPathSampling):
    def _cal_commitor(self, pos, cell, side_array):
        del cell, side_array
        committor = pos[0, :1]
        return (committor[0] > 0).to(torch.int64), committor


class CellOnlyBias(MetaDProcedure):
    def __init__(self):
        super().__init__()

    def _cal_bias(self, pos, cell, side_array, cv_traj):
        return cell[0, 0].square(), cell[0, :1].detach()


class ConstantBias(MetaDProcedure):
    def __init__(self):
        super().__init__()

    def _cal_bias(self, pos, cell, side_array, cv_traj):
        value = pos.new_ones(())
        return value, value.reshape(1)


def _bias_inputs(saved: int = 3) -> dict[str, torch.Tensor]:
    return {
        "positions": torch.tensor(
            [[0.2, 0.0, 0.0], [1.1, 0.0, 0.0]], dtype=torch.double
        ),
        "cell": torch.diag(torch.tensor([8.0, 9.0, 10.0], dtype=torch.double)),
        "side_array": torch.tensor([[0, 1], [1, 0]], dtype=torch.int64),
        "cv_traj": torch.linspace(-0.5, 0.5, 6, dtype=torch.double).reshape(-1, 1),
        "bias_traj": torch.linspace(0.0, 0.1, 6, dtype=torch.double),
        "saved_cv_nums": torch.tensor(saved, dtype=torch.int32),
    }


@pytest.mark.parametrize(
    ("saved", "edge_count"), [(0, 0), (1, 1), (6, 2), (6, 8)]
)
def test_bias_joint_export_matches_legacy_for_dynamic_history(
    saved: int, edge_count: int
):
    model = CartesianWTMetaD().double().eval()
    raw = _bias_inputs(saved)
    if edge_count == 0:
        raw["side_array"] = torch.empty((0, 2), dtype=torch.int64)
    else:
        raw["side_array"] = torch.tensor(
            ([[0, 1], [1, 0]] * 4)[:edge_count], dtype=torch.int64
        )
    legacy = model(dict(raw))
    trace = _active_history_inputs(_bias_inputs(3), 6)
    trace_ordered = tuple(trace[name] for name in BIAS_INPUTS)
    adapter = _capture_bias_joint(model, trace_ordered)
    edge_dim = torch.export.Dim("n_edges", min=0, max=8)
    history_dim = torch.export.Dim("history_size", min=0, max=6)
    exported = torch.export.export(
        adapter,
        trace_ordered,
        dynamic_shapes=(None, None, {0: edge_dim}, {0: history_dim}, {0: history_dim}, None),
        strict=False,
    )
    active = _active_history_inputs(raw, 6)
    ordered = tuple(active[name] for name in BIAS_INPUTS)
    actual = exported.module()(*ordered)
    expected = (legacy["cv_now"], legacy["bias"], legacy["forces"], legacy["virial"])
    for observed, reference in zip(actual, expected):
        torch.testing.assert_close(observed, reference, rtol=1.0e-10, atol=1.0e-10)


def test_bias_joint_materializes_disconnected_cell_gradient_without_zero_link():
    model = PositionOnlyBias().double().eval()
    raw = _bias_inputs(0)
    active = _active_history_inputs(raw, 6)
    ordered = tuple(active[name] for name in BIAS_INPUTS)
    cv, bias, forces, virial = _capture_bias_joint(model, ordered)(*ordered)
    torch.testing.assert_close(cv, raw["positions"][0, :1])
    torch.testing.assert_close(bias, raw["positions"][0, 0].square())
    assert forces[0, 0] != 0
    assert torch.count_nonzero(virial) == 0


def test_torchscript_bundle_manifest_and_runner(tmp_path: Path):
    model = MinimalMonitor().double().eval()
    inputs = {
        "positions": torch.tensor([[0.2, 0.0, 0.0]], dtype=torch.double),
        "cell": torch.eye(3, dtype=torch.double),
        "side_array": torch.empty((0, 2), dtype=torch.int64),
    }
    bundle = export_model_bundle(
        model,
        inputs,
        tmp_path / "GASCVModel",
        route="monitor",
        formats=("torchscript",),
        deployment_backend="torchscript",
        max_neighbors=4,
    )
    assert bundle.torchscript and bundle.torchscript.is_file()
    manifest = json.loads(bundle.manifest.read_text(encoding="utf-8"))
    assert manifest["schema_version"] == 1
    assert manifest["route"] == "monitor"
    assert manifest["artifact_backends"] == ["torchscript"]
    assert manifest["scientific"]["model_name"] == "MinimalMonitor"
    assert manifest["scientific"]["cv_components"] == [
        {
            "index": 0,
            "name": "cv_0",
            "unit": "model_native_unspecified",
            "level": "model_defined",
            "periodic": False,
            "period_min": None,
            "period_max": None,
            "reducer": "model_defined",
        }
    ]
    assert manifest["scientific"]["monitor"]["status_vocabulary"] == "model_defined"
    assert manifest["abi"]["input_names"] == ["positions", "cell", "side_array"]
    assert manifest["artifacts"]["torchscript"]["sha256"]
    output = ArtifactRunner(bundle.manifest)(inputs)
    assert int(output["status"].item()) == 1
    torch.testing.assert_close(output["commitor"], torch.tensor([0.2], dtype=torch.double))


def test_registered_tensor_audit_includes_path():
    class Bad(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.value = torch.ones(1)

    class Parent(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.child = Bad()

    assert audit_unregistered_tensors(Parent()) == ["child.value"]


def test_opes_aoti_compile_options_are_mandatory_and_route_scoped():
    requested = {"allow_buffer_reuse": True, "inplace_buffers": True}
    opes = _aoti_compile_configs("opes", {"pygas.route": "opes"}, requested)
    monitor = _aoti_compile_configs(
        "monitor", {"pygas.route": "monitor"}, requested
    )

    assert opes["allow_buffer_reuse"] is False
    assert opes["inplace_buffers"] is False
    assert monitor["allow_buffer_reuse"] is True
    assert monitor["inplace_buffers"] is True
    assert opes["aot_inductor.metadata"] == {"pygas.route": "opes"}


def test_wtmetad_reweighting_reads_parameters_from_bundle_manifest(tmp_path: Path):
    bundle = export_model_bundle(
        CartesianWTMetaD().double().eval(),
        _bias_inputs(0),
        tmp_path / "GASCVModel",
        route="bias",
        formats=("torchscript",),
        deployment_backend="torchscript",
        max_neighbors=4,
    )
    reweighting = WTMetaDReweighting.from_artifact(bundle.manifest)
    torch.testing.assert_close(
        reweighting.bias.sigma, torch.tensor([0.25], dtype=torch.double)
    )
    assert reweighting.bias.temper == pytest.approx(300.0)
    assert reweighting.bias.bias_factor == pytest.approx(10.0)


def test_aoti_runner_rejects_manifest_artifact_hash_mismatch(tmp_path: Path):
    package = tmp_path / "GASCVModel.pt2"
    package.write_bytes(b"not-a-real-package")
    manifest = {
        "schema": "pygas-artifact-v1",
        "schema_version": 1,
        "abi_version": 1,
        "route": "monitor",
        "deployment_backend": "aoti",
        "toolchain": {"torch_version": torch.__version__},
        "artifacts": {
            "aoti": {
                "path": package.name,
                "sha256": "0" * 64,
            }
        },
    }
    (tmp_path / "GASCVModel.manifest.json").write_text(
        json.dumps(manifest), encoding="utf-8"
    )
    with pytest.raises(RuntimeError, match="SHA-256 mismatch"):
        ArtifactRunner(package, device="cuda")


@pytest.mark.parametrize(
    ("invalid_fields", "error"),
    [
        ({}, "manifest deployment_backend must be torchscript or aoti"),
        ({"deployment_backend": "eager"}, "manifest deployment_backend must be torchscript or aoti"),
        ({"deployment_backend": "aoti"}, "manifest has no aoti artifact"),
        (
            {"deployment_backend": "aoti", "artifacts": {"aoti": {"path": "GASCVModel.pt"}}},
            "manifest aoti artifact path must end in .pt2",
        ),
    ],
)
def test_manifest_requires_an_explicit_declared_artifact_backend(tmp_path, invalid_fields, error):
    manifest = tmp_path / "GASCVModel.manifest.json"
    payload = {
        "schema": "pygas-artifact-v1",
        "abi_version": 1,
        "artifacts": {"torchscript": {"path": "GASCVModel.pt"}},
        **invalid_fields,
    }
    manifest.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ValueError, match=error):
        ArtifactRunner(manifest)


class CartesianAcceleratedWTMetaD(WTMetaDProcedure):
    def __init__(self, bias: torch.nn.Module):
        super().__init__()
        self.cv_dim = int(bias.sigma.numel())
        self.metad = bias

    def _cal_bias(self, pos, cell, side_array, cv_traj, bias_traj):
        del side_array
        cv = pos[0, : self.cv_dim] + 0.1 * cell.diagonal()[: self.cv_dim]
        return self.metad(cv, cv_traj, bias_traj), cv.detach()


STATEFUL_METAD_TYPES = (
    WTMetaDGaussianCachedWeightsBias,
    WTMetaDGaussianCachedHistoryBias,
    MetaDGaussianNeighborListBias,
    WTMetaDGaussianNeighborListBias,
    MetaDGaussianGridBias,
    WTMetaDGaussianGridBias,
)


def _accelerated_metad(bias_type):
    kwargs = {
        "sigma": torch.tensor([0.25, 0.4], dtype=torch.double),
        "weight": torch.tensor([0.1], dtype=torch.double),
        "scale": torch.ones(2, dtype=torch.double),
    }
    if bias_type.__name__.startswith("WT"):
        kwargs.update(temp=300.0, bias_factor=10.0)
    if issubclass(bias_type, MetaDGaussianGridBias):
        kwargs.update(
            grid_min=torch.tensor([-2.0, -2.0], dtype=torch.double),
            grid_spacing=torch.ones(2, dtype=torch.double),
            initial_grid=torch.zeros((3, 7, 7), dtype=torch.double),
            update_offsets=torch.zeros((1, 2), dtype=torch.long),
            update_kernel=torch.tensor([[1.0], [0.0], [0.0]], dtype=torch.double),
            initial_history_size=0,
        )
    return CartesianAcceleratedWTMetaD(bias_type(**kwargs)).double().eval()


def _accelerated_bias_inputs(saved=3):
    inputs = _bias_inputs(saved)
    inputs["cv_traj"] = torch.cat(
        (inputs["cv_traj"], inputs["cv_traj"] + 0.4), dim=1
    )
    return inputs


@pytest.mark.parametrize("bias_type", STATEFUL_METAD_TYPES)
@pytest.mark.parametrize("formats", [("aoti",), ("torchscript", "aoti")])
def test_stateful_metad_aoti_rejected_before_export_without_fallback(
    tmp_path: Path, bias_type, formats
):
    model = _accelerated_metad(bias_type)
    stem = tmp_path / "GASCVModel"
    originals = {
        path: b"preserved prior artifact"
        for path in (
            stem.with_suffix(".pt"),
            stem.with_suffix(".pt2"),
            tmp_path / "GASCVModel.manifest.json",
        )
    }
    for path, content in originals.items():
        path.write_bytes(content)

    # CPU inputs also prove the state-contract error precedes toolchain checks.
    with pytest.raises(ValueError, match="functional state ABI") as error:
        export_model_bundle(
            model,
            _accelerated_bias_inputs(),
            stem,
            route="bias",
            formats=formats,
            deployment_backend="aoti",
            max_neighbors=4,
            overwrite=True,
        )
    message = str(error.value)
    assert f"metad ({bias_type.__name__})" in message
    assert "formats=('torchscript',)" in message
    assert "No automatic fallback" in message
    for path, content in originals.items():
        assert path.read_bytes() == content
    assert model.metad.cached_history_size in (-1, 0)


def test_aoti_state_contract_catches_nested_subclasses():
    class CustomCache(WTMetaDGaussianCachedWeightsBias):
        pass

    cache = _accelerated_metad(WTMetaDGaussianCachedWeightsBias).metad
    cache = CustomCache(cache.sigma, cache.weight, cache.scale, temp=300.0)
    model = torch.nn.ModuleDict({"biases": torch.nn.ModuleList([cache])})
    with pytest.raises(ValueError, match=r"biases.0 \(CustomCache\)"):
        _ensure_aoti_state_contract(model)


@pytest.mark.parametrize("bias_type", STATEFUL_METAD_TYPES)
def test_stateful_metad_torchscript_bundle_keeps_legacy_route(
    tmp_path: Path, bias_type
):
    model = _accelerated_metad(bias_type)
    bundle = export_model_bundle(
        model,
        _accelerated_bias_inputs(3),
        tmp_path / "GASCVModel",
        route="bias",
        formats=("torchscript",),
        deployment_backend="torchscript",
        max_neighbors=4,
    )
    assert bundle.torchscript and bundle.torchscript.is_file()
    assert bundle.aoti is None
    runner = ArtifactRunner(bundle.manifest)
    # Metadata generation must warm a separate copy, never the saved .pt.
    assert model.metad.cached_history_size in (-1, 0)
    assert int(runner.model.metad.cached_history_size) == model.metad.cached_history_size
    for saved in (3, 3, 6):
        inputs = _accelerated_bias_inputs(saved)
        observed = runner(inputs)
        expected = model(dict(inputs))
        for name in ("cv_now", "bias", "forces", "virial"):
            torch.testing.assert_close(observed[name], expected[name])
    assert int(runner.model.metad.cached_history_size) == 6


@pytest.mark.parametrize("bias_type", [MetaDGaussianCutoffBias, WTMetaDGaussianCutoffBias])
def test_stateless_cutoff_remains_allowed_by_aoti_state_contract(bias_type):
    _ensure_aoti_state_contract(_accelerated_metad(bias_type))


@pytest.mark.parametrize("bias_type", [MetaDGaussianCutoffBias, WTMetaDGaussianCutoffBias])
@pytest.mark.parametrize("saved", [0, 1, 6])
def test_cutoff_bias_joint_export_matches_legacy_dynamic_history(bias_type, saved):
    model = _accelerated_metad(bias_type)
    inputs = _accelerated_bias_inputs(saved)
    legacy = model(dict(inputs))
    trace = _active_history_inputs(_accelerated_bias_inputs(3), 6)
    ordered = tuple(trace[name] for name in BIAS_INPUTS)
    adapter = _capture_bias_joint(model, ordered)
    edge_dim = torch.export.Dim("n_edges", min=0, max=8)
    history_dim = torch.export.Dim("history_size", min=0, max=6)
    exported = torch.export.export(
        adapter,
        ordered,
        dynamic_shapes=(None, None, {0: edge_dim}, {0: history_dim}, {0: history_dim}, None),
        strict=False,
    )
    active = _active_history_inputs(inputs, 6)
    actual = exported.module()(*(active[name] for name in BIAS_INPUTS))
    expected = (legacy["cv_now"], legacy["bias"], legacy["forces"], legacy["virial"])
    for observed, reference in zip(actual, expected):
        torch.testing.assert_close(observed, reference, rtol=1.0e-10, atol=1.0e-10)


def test_standard_position_only_torchscript_bundle_keeps_functional_metadata(tmp_path):
    bundle = export_model_bundle(
        PositionOnlyBias().double().eval(),
        _bias_inputs(0),
        tmp_path / "position-only",
        route="bias",
        formats=("torchscript",),
        deployment_backend="torchscript",
        max_neighbors=4,
    )
    assert bundle.torchscript and bundle.torchscript.is_file()
    outputs = torch.jit.load(str(bundle.torchscript))(_bias_inputs(0))
    assert torch.count_nonzero(outputs["forces"]) == 1
    assert torch.count_nonzero(outputs["virial"]) == 0
    assert bundle.aoti is None
    manifest = json.loads(bundle.manifest.read_text(encoding="utf-8"))
    output_specs = {entry["name"]: entry for entry in manifest["abi"]["outputs"]}
    assert output_specs["forces"]["shape"] == [2, 3]
    assert output_specs["virial"]["shape"] == [9]


@pytest.mark.parametrize("cast_history", [True, False])
def test_mixed_precision_wt_history_and_virial_match_across_adapters(cast_history):
    model = CartesianWTMetaD().double().eval()
    model.use_cv_internal_dtype = True
    model.cv_internal_dtype = torch.float32
    model.cast_history_internal_dtype = cast_history
    inputs = _bias_inputs(3)
    eager = model(dict(inputs))
    expected = tuple(eager[key] for key in ("cv_now", "bias", "forces", "virial"))
    ordered = tuple(inputs[key] for key in BIAS_INPUTS)
    active_inputs = _active_history_inputs(inputs, 6)
    active = tuple(active_inputs[key] for key in BIAS_INPUTS)
    for outputs in (make_export_adapter(model, "bias")(*ordered),
                    _capture_bias_joint(model, active)(*active)):
        for actual, reference in zip(outputs, expected):
            torch.testing.assert_close(actual, reference, rtol=1e-10, atol=1e-10)


@pytest.mark.parametrize("kind,nonzero_virial", [(CellOnlyBias, 1), (ConstantBias, 0)])
def test_zero_force_for_disconnected_position(kind, nonzero_virial):
    model = kind().double().eval()
    inputs = _bias_inputs(0)
    for implementation in (model, torch.jit.script(model)):
        result = implementation(dict(inputs))
        assert torch.count_nonzero(result["forces"]) == 0
        assert torch.count_nonzero(result["virial"]) == nonzero_virial
    with torch.no_grad(), pytest.raises(RuntimeError, match="autograd"):
        model(dict(inputs))
