from dataclasses import replace
from types import ModuleType

import pytest
import torch

from pygas.base.bias import MaskedMeanDistanceUmbrella
from pygas.base.combine import MetaDProcedure
from pygas.runtime import BiasRuntime, SamplingConfig
from tests.opes_models import CartesianOPES
from tests.test_artifact import STATEFUL_METAD_TYPES, _accelerated_metad, _bias_inputs
from tests.test_opes import config as opes_config


class EagerOnlyBias(MetaDProcedure):
    def __init__(self, center=0.5):
        super().__init__()
        self.center = center
        self.register_buffer("stiffness", torch.tensor(0.3, dtype=torch.float64))

    def _cal_bias(self, pos, cell, side_array, cv_traj):
        # A set membership test intentionally requires the Python executor.
        if side_array.shape[0] not in {0, 2}:
            raise ValueError("expected zero or two directed pairs")
        cv = (pos[0, 0] + 0.1 * cell[0, 0]).reshape(1)
        return self.stiffness * (cv[0] - self.center).square(), cv


def geometry():
    inputs = _bias_inputs()
    return tuple(inputs[name] for name in ("positions", "cell", "side_array"))


_eager_cv_helper = ModuleType("eager_cv_helper")
_eager_cv_helper.offset = 0.7


class CustomCV(torch.nn.Module):
    def __init__(self, scale):
        super().__init__()
        self.transform = lambda position: scale * position + _eager_cv_helper.offset
        self.register_buffer("scalar", torch.tensor(1.0, dtype=torch.bfloat16))

    def forward(self, positions, cell):
        value = self.transform(positions[0, 0]) + 0.05 * cell[0, 0]
        return (self.scalar * value).reshape(1)


class CustomCVBias(EagerOnlyBias):
    def __init__(self, scale):
        super().__init__()
        self.cv = CustomCV(scale)

    def _cal_bias(self, pos, cell, side_array, cv_traj):
        value = self.cv(pos, cell)
        return self.stiffness * value[0].square(), value


class LayoutBias(EagerOnlyBias):
    def __init__(self, strided):
        super().__init__()
        weight = torch.tensor([[1., 2.], [3., 4.]], dtype=torch.float64)
        self.register_buffer("weight", weight.T.contiguous().T if strided else weight)

    def _cal_bias(self, pos, cell, side_array, cv_traj):
        cv = (pos[0, 0] + 0.1 * cell[0, 0]).reshape(1)
        return cv[0] * (1.0 if self.weight.is_contiguous() else 2.0), cv


def test_static_resident_publication_advances_clock_and_owns_packet(tmp_path):
    config = SamplingConfig("static", (6, 6), 1, 2.0, 3, log_interval=2)
    runtime = BiasRuntime(EagerOnlyBias(), config, device="cpu", backend="eager", log_dir=tmp_path)
    runtime.commit(runtime.evaluate(*geometry()))
    old_candidate = runtime.evaluate(*geometry())
    packet = {name: value + 1 for name, value in old_candidate.values.items()}
    runtime._publish_static_packet(packet, step=2)
    assert (runtime.last_step, runtime.revision) == (2, 3)
    assert runtime.state["saved_cv_nums"].item() == 0
    with pytest.raises(ValueError, match="stale"):
        runtime.commit(old_candidate)

    # A geometry refresh can change the packet at the same committed step.
    packet["forces"].zero_()
    assert not torch.equal(runtime.current["forces"], packet["forces"])
    runtime._publish_static_packet(packet, step=2)
    assert (runtime.last_step, runtime.revision) == (2, 3)
    torch.testing.assert_close(runtime.current["forces"], packet["forces"])
    assert (tmp_path / "GASCVsteps.txt").read_text().splitlines() == ["#! FIELDS step", "0"]

    with pytest.raises(ValueError, match="clock"):
        runtime._publish_static_packet(packet, step=1)
    packet["forces"].fill_(torch.nan)
    with pytest.raises(ValueError, match="nonfinite bias output"):
        runtime._publish_static_packet(packet, step=3)
    assert (runtime.last_step, runtime.revision) == (2, 3)
    assert not runtime.current["forces"].any()

    resumed = BiasRuntime(EagerOnlyBias(), config, device="cpu", backend="eager")
    resumed.load_state_dict(runtime.state_dict())
    assert (resumed.last_step, resumed.revision, resumed.model_calls) == (2, 3, 0)
    for name, value in runtime.current.items():
        torch.testing.assert_close(resumed.current[name], value)


def test_eager_checkpoint_identifies_tensor_layout():
    config = SamplingConfig("static", (6, 6), 1, 2.0, 3)
    original = BiasRuntime(LayoutBias(False), config, device="cpu", backend="eager")
    strided = BiasRuntime(LayoutBias(True), config, device="cpu", backend="eager")
    torch.testing.assert_close(original.runner.model.weight, strided.runner.model.weight)
    assert strided.evaluate(*geometry()).values["bias"].item() == 2.0
    assert original.evaluate(*geometry()).values["bias"].item() == 1.0
    with pytest.raises(ValueError, match="checkpoint/model/configuration mismatch"):
        strided.load_state_dict(original.state_dict())


def test_eager_checkpoint_identifies_nested_cv_closure_and_module_constants(monkeypatch):
    config = SamplingConfig("static", (6, 6), 1, 2.0, 3)

    def fresh(scale):
        return BiasRuntime(CustomCVBias(scale), config, device="cpu", backend="eager")

    runtime = fresh(2.0)
    runtime.commit(runtime.evaluate(*geometry()))
    checkpoint = runtime.state_dict()
    fresh(2.0).load_state_dict(checkpoint)
    with pytest.raises(ValueError, match="checkpoint/model/configuration mismatch"):
        fresh(2.1).load_state_dict(checkpoint)
    monkeypatch.setattr(_eager_cv_helper, "offset", 0.8)
    with pytest.raises(ValueError, match="checkpoint/model/configuration mismatch"):
        fresh(2.0).load_state_dict(checkpoint)


def test_eager_only_model_runs_and_restarts_without_jit(monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("The eager model path touched TorchScript or model file I/O")

    for name in ("script", "save", "load", "optimized_execution"):
        monkeypatch.setattr(torch.jit, name, forbidden)
    monkeypatch.setattr(torch, "save", forbidden)
    monkeypatch.setattr(torch, "load", forbidden)

    config = SamplingConfig("static", (6, 6), 1, 2.0, 3)
    original = EagerOnlyBias()
    runtime = BiasRuntime(original, config, device="cpu", backend="eager")
    assert runtime.backend == "eager"
    assert runtime.runner.model is not original
    assert original.training
    first = runtime.evaluate(*geometry())
    runtime.commit(first)
    torch.testing.assert_close(first.values["cv_now"], torch.tensor([1.0], dtype=torch.float64))
    torch.testing.assert_close(first.values["bias"], torch.tensor(0.075, dtype=torch.float64))

    checkpoint = runtime.state_dict()
    restarted = BiasRuntime(EagerOnlyBias(), config, device="cpu", backend="eager")
    restarted.load_state_dict(checkpoint)
    for name, expected in first.values.items():
        torch.testing.assert_close(restarted.evaluate(*geometry()).values[name], expected)

    changed_tensor = EagerOnlyBias()
    changed_tensor.stiffness.fill_(0.4)
    for model, changed_config in (
        (EagerOnlyBias(center=0.6), config),
        (changed_tensor, config),
        (EagerOnlyBias(), replace(config, neighbor_rc=2.5)),
    ):
        incompatible = BiasRuntime(model, changed_config, device="cpu", backend="eager")
        with pytest.raises(ValueError, match="checkpoint/model/configuration mismatch"):
            incompatible.load_state_dict(checkpoint)


def test_eager_without_checkpointable_attributes_can_still_evaluate_and_commit():
    config = SamplingConfig("static", (6, 6), 1, 2.0, 3)
    model = EagerOnlyBias()
    model.opaque_marker = object()
    runtime = BiasRuntime(model, config, device="cpu", backend="eager")
    runtime.commit(runtime.evaluate(*geometry()))
    assert runtime.last_step == 0
    with pytest.raises(TypeError, match="Eager checkpoint unavailable.*object"):
        runtime.state_dict()
    checkpoint = BiasRuntime(EagerOnlyBias(), config, device="cpu", backend="eager").state_dict()
    with pytest.raises(TypeError, match="Eager checkpoint unavailable.*object"):
        runtime.load_state_dict(checkpoint)
    assert runtime.last_step == 0


def test_eager_runtime_enables_autograd_under_no_grad():
    config = SamplingConfig("static", (6, 6), 1, 2.0, 3)
    with torch.no_grad():
        runtime = BiasRuntime(EagerOnlyBias(), config, device="cpu", backend="eager")
        result = runtime.evaluate(*geometry()).values
        assert not torch.is_grad_enabled()

    assert torch.count_nonzero(result["forces"]) == 1
    assert torch.count_nonzero(result["virial"]) == 1
    for name, expected in runtime.evaluate(*geometry()).values.items():
        torch.testing.assert_close(result[name], expected, rtol=0, atol=0)

    with torch.inference_mode():
        with pytest.raises(RuntimeError, match="Leave torch.inference_mode"):
            runtime.evaluate(*geometry())
        with pytest.raises(RuntimeError, match="Leave torch.inference_mode"):
            BiasRuntime(EagerOnlyBias(), config, device="cpu", backend="eager")


def test_file_backend_selection_and_checkpoint_identity(tmp_path):
    model = CartesianOPES(opes_config())
    config = SamplingConfig("opes", (6, 6), 1, 2.0, 3)
    in_memory = BiasRuntime(model, config, device="cpu")
    scripted = BiasRuntime(model, config, device="cpu", backend="torchscript")
    assert in_memory.backend == scripted.backend == "torchscript"
    scripted.load_state_dict(in_memory.state_dict())
    incomplete_checkpoint = in_memory.state_dict()
    del incomplete_checkpoint["neighbor_protocol"]
    with pytest.raises(ValueError, match="checkpoint neighbor protocol mismatch"):
        scripted.load_state_dict(incomplete_checkpoint)

    path = tmp_path / "GASCVModel.pt"
    torch.jit.save(scripted.runner.model, str(path))
    runtime = BiasRuntime(path, config, device="cpu", backend="torchscript")
    BiasRuntime(path, config, device="cpu").load_state_dict(runtime.state_dict())
    with pytest.raises(ValueError, match="artifact backend torchscript"):
        BiasRuntime(path, config, device="cpu", backend="aoti")
    with pytest.raises(ValueError, match="Python nn.Module"):
        BiasRuntime(path, config, device="cpu", backend="eager")


def test_eager_and_scripted_opes_match_through_speculation_and_resume():
    config = SamplingConfig("opes", (6, 6), 1, 2.0, 3, kernel_capacity=16)
    model = CartesianOPES(opes_config())
    eager = BiasRuntime(model, config, device="cpu", backend="eager")
    scripted = BiasRuntime(model, config, device="cpu", backend="torchscript")
    for name, expected in scripted.state.items():
        torch.testing.assert_close(eager.state[name], expected, rtol=0, atol=0)
    pos, cell, edges = geometry()
    for step in range(6):
        positions = pos + 0.03 * step
        probe = eager.evaluate(positions + 0.1, cell, edges)
        candidate = eager.evaluate(positions, cell, edges)
        reference = scripted.evaluate(positions, cell, edges)
        for name, expected in reference.values.items():
            torch.testing.assert_close(candidate.values[name], expected, rtol=1e-10, atol=1e-10)
        eager.commit(candidate)
        scripted.commit(reference)
        with pytest.raises(ValueError, match="stale"):
            eager.commit(probe)
        if step == 3:
            restarted = BiasRuntime(model, config, device="cpu", backend="eager")
            restarted.load_state_dict(eager.state_dict())
            eager = restarted


@pytest.mark.parametrize("count", [0, 2])
def test_masked_static_model_available_to_both_python_backends(count):
    config = SamplingConfig("static", (6, 6), 1, 2.0, 3)
    model = MaskedMeanDistanceUmbrella(0.5, 0.3)
    positions, cell, edges = geometry()
    padded = torch.zeros((6, 2), dtype=torch.int64)
    padded[:count] = edges[:count]
    mask = torch.arange(6) < count
    pair_count = torch.tensor(count, dtype=torch.int64)
    eager = BiasRuntime(model, config, device="cpu", backend="eager")
    scripted = BiasRuntime(model, config, device="cpu", backend="torchscript")
    values = eager.evaluate_masked(positions, cell, padded, mask, pair_count).values
    for name, expected in scripted.evaluate_masked(positions, cell, padded, mask, pair_count).values.items():
        torch.testing.assert_close(values[name], expected, rtol=0, atol=1e-12)
    with pytest.raises(ValueError, match="count/prefix mismatch"):
        eager.evaluate_masked(positions, cell, padded, ~mask, pair_count)


@pytest.mark.parametrize("bias_type", STATEFUL_METAD_TYPES)
@pytest.mark.parametrize("backend", ["eager", "torchscript"])
def test_metad_history_cache_isolated_on_restore_and_replacement(bias_type, backend):
    config = SamplingConfig("wtmetad", (6, 6), 2, 2.0, 3, history_capacity=8, deposit_interval=2)
    model = _accelerated_metad(bias_type)
    runtime = BiasRuntime(model, config, device="cpu", backend=backend)
    reference = BiasRuntime(model, config, device="cpu", backend=backend)
    pos, cell, edges = geometry()
    for _ in range(3):
        runtime.commit(runtime.evaluate(pos, cell, edges))
    before = runtime.evaluate(pos, cell, edges)
    checkpoint = runtime.state_dict()
    checkpoint["state"]["cv_traj"][0].add_(0.35)
    checkpoint["state"]["bias_traj"][0].add_(0.2)
    reference.load_state_dict(checkpoint)
    expected = reference.evaluate(pos, cell, edges)

    runtime.load_state_dict(checkpoint)
    with pytest.raises(ValueError, match="stale"):
        runtime.commit(before)
    actual = runtime.evaluate(pos, cell, edges)
    for name in expected.values:
        torch.testing.assert_close(actual.values[name], expected.values[name], rtol=0, atol=0)
    assert not torch.equal(before.values["bias"], actual.values["bias"])

    for name in ("cv_traj", "bias_traj"):
        runtime.state[name][0].sub_(0.1)
    with pytest.raises(ValueError, match="stale"):
        runtime.commit(actual)
    updated = runtime.evaluate(pos, cell, edges)
    reference.load_state_dict(runtime.state_dict())
    for name, expected in reference.evaluate(pos, cell, edges).values.items():
        torch.testing.assert_close(updated.values[name], expected, rtol=0, atol=0)
