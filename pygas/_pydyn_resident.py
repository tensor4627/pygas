"""Optional native execution binding registered by the PyDyn bridge."""
import hashlib
import io

import torch
from pydyn.dynamics.resident_api import ResidentBinding, register_resident_provider
from pydyn.forces import ForceEvaluator, LinearCombinationForceModel, NEPForceModel
from pydyn.neighbors.shared import NeighborView, SharedNeighborList

from .base.artifact import ArtifactRunner
from .pydyn import PyGASForceModel, _geometry_matches
from .runtime import BiasRuntime, SamplingConfig, _InMemoryRunner


def _originals(cls, names):
    return {name: getattr(cls, name, None) for name in names.split()}


def _unchanged(instance, methods):
    attributes, cls = vars(instance), type(instance)
    return all(name not in attributes and getattr(cls, name, None) is original
               for name, original in methods.items())


_BIAS_METHODS = _originals(PyGASForceModel, """
    validate force_evaluators state_dict load_state_dict cache_parameter_key neighbor_request
    on_initialize before_step geometry_changed after_step on_error on_finalize
    _check_geometry _remember_geometry _assert_geometry _inputs _set_results _evaluate
    compute compute_fresh resolve_properties invalidate_results begin_batch end_batch
""")
_RUNTIME_METHODS = _originals(BiasRuntime, """
    evaluate _evaluate_prevalidated _evaluate commit _deposits _check_history_caches
    state_dict load_state_dict _publish_static_packet _validate_values _write_logs _append
""")
_RUNNER_METHODS = {cls: _originals(cls, "__call__") for cls in (_InMemoryRunner, ArtifactRunner)}
_VIEW_METHODS = _originals(NeighborView, "find_neighbor find_candidate_csr find_csr find_minimum_pairs _minimum_pairs")
_SERVICE_METHODS = _originals(SharedNeighborList, "_prepare _find view invalidate")
_PROPERTIES = frozenset(PyGASForceModel.implemented_properties)


def _trusted_bias(bias):
    if type(bias) is not PyGASForceModel or bias.debug_neighbor_checks is not False:
        return False
    runtime = bias.runtime
    if (type(runtime) is not BiasRuntime or type(runtime.config) is not SamplingConfig
            or runtime.config.mode != "static"
            or runtime.neighbor_protocol != "pairs_v1" or runtime._history_caches is not None):
        return False
    runner = runtime.runner
    methods = _RUNNER_METHODS.get(type(runner))
    return (methods is not None and runtime.backend == "torchscript"
            and isinstance(runner.model, torch.jit.ScriptModule)
            and frozenset(bias.implemented_properties) == _PROPERTIES
            and all(type(value) is torch.Tensor and not value.is_inference()
                    for value in runtime.state.values())
            and _unchanged(runner, methods) and _unchanged(runtime, _RUNTIME_METHODS)
            and _unchanged(bias, _BIAS_METHODS))


def _parts(model):
    physical, bias = model.components.values()
    return (bias, physical) if type(physical) is PyGASForceModel else (physical, bias)


def _matches(model):
    if (type(model) is not LinearCombinationForceModel or len(model.components) != 2
            or model.retain_component_energy or any(weight != 1.0 for weight in model.weights.values())
            or frozenset(model.implemented_properties) != _PROPERTIES):
        return False
    physical, bias = _parts(model)
    return (type(physical) is NEPForceModel and frozenset(physical.implemented_properties) == _PROPERTIES
            and _trusted_bias(bias))


def _neighbor_key(provider):
    view = provider.neighbor_list
    if type(view) is NeighborView:
        return id(view), id(view.service), view.name, getattr(view, "_request", None)
    return id(view),


def _composition_key(model):
    physical, bias = _parts(model)
    runtime = bias.runtime
    return (tuple((name, id(provider)) for name, provider in model.components.items()),
            tuple(model.weights.items()), id(runtime), id(runtime.runner), id(runtime.runner.model),
            runtime.fingerprint, runtime.config, runtime.log_dir,
            _neighbor_key(bias), _neighbor_key(physical),
            tuple((name, id(value), value._version) for name, value in runtime.state.items()))


class _StaticBinding(ResidentBinding):
    implementation = "Original pyGAS TorchScript forward/backward (dynamic pairs)"

    def __init__(self, evaluator, provider):
        self.evaluator = evaluator
        self.composition = provider
        self.physical, self.bias = _parts(provider)
        super().__init__(ForceEvaluator.from_model(self.physical))
        self.hooks = [self.bias]

    def unsupported(self, sim):
        registry = self.evaluator.registry
        if (getattr(sim.ensemble, "force_evaluator", None) is not self.evaluator
                or registry.default_model is not self.composition
                or any(registry.model_for(prop) is not self.composition for prop in _PROPERTIES)):
            return "PyGAS resident execution requires one unmodified force and diagnostic route"
        if sim.state.has_extension("spin"):
            return "PyGAS resident execution requires a non-spin trajectory"
        if any(getattr(module, "training", False) for module in self.bias.runtime.runner.model.modules()):
            return "PyGAS resident execution requires TorchScript evaluation mode"
        return None

    def neighbor_parameters(self, service):
        config = self.bias.runtime.config
        return config.neighbor_rc, config.max_neighbors

    def check_neighbor_service(self, service):
        if (type(service) is not SharedNeighborList or not _unchanged(service, _SERVICE_METHODS)
                or self.physical.neighbor_backend != "pydyn"):
            return False
        for provider in (self.physical, self.bias):
            view = provider.neighbor_list
            request = getattr(view, "_request", None)
            if (type(view) is not NeighborView or view.service is not service
                    or not _unchanged(view, _VIEW_METHODS)
                    or request != provider.neighbor_request()
                    or getattr(service, "_requests", {}).get(view.name) != request):
                return False
        return True

    @property
    def artifact(self):
        with io.BytesIO() as buffer:
            torch.jit.save(self.bias.runtime.runner.model, buffer)
            return buffer.getvalue()

    @property
    def history(self):
        return self.bias.runtime.state

    @property
    def cv_size(self):
        return self.bias.runtime.config.cv_size

    @property
    def log_interval(self):
        runtime = self.bias.runtime
        return runtime.config.log_interval if runtime.log_dir is not None else None

    def key(self):
        return _composition_key(self.composition)

    def model_signature(self):
        return hashlib.sha256(self.artifact).digest()

    def validate(self, execution):
        sim = execution.sim
        reason = self.unsupported(sim)
        if reason or not self.check_neighbor_service(execution.service):
            raise RuntimeError(reason or "Shared neighbors changed. Call prepare() again")
        bias = self.bias
        if (bias._sim is not sim or bias._failed or bias._active or bias._dirty or bias._pending is not None
                or bias._dt != sim.dt or bias._packet_step != sim.step_count
                or bias.runtime.last_step != sim.step_count or bias.runtime.revision != sim.step_count + 1):
            raise RuntimeError("Native MD and sampling clocks or state diverged")

    def record_calls(self, delta):
        self.bias.runtime.model_calls += delta

    def publish(self, execution):
        bias = self.bias
        step = execution.committed_step
        if step != execution.sim.step_count:
            raise RuntimeError("Native MD and sampling clocks diverged")
        values = execution.committed_values()
        bias.runtime._publish_static_packet(values, step=step)
        bias._set_results(values)
        bias._packet_step = step
        bias._remember_geometry(execution.sim.state)

    def publish_boundary(self, execution):
        if not _geometry_matches(execution.sim.state, self.bias._geometry):
            execution.refresh_at_current_step()

    def write_logs(self):
        runtime = self.bias.runtime
        runtime._write_logs(runtime.current)


register_resident_provider(LinearCombinationForceModel, matches=_matches, binding=_StaticBinding,
                           key=_composition_key, hook_type=PyGASForceModel, trusted_hook=_trusted_bias)
