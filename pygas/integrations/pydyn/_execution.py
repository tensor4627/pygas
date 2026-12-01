"""Sampling-owned bindings for core prepared and resident execution."""
import hashlib
import io
import cupy as cp
import torch
from pydyn.dynamics._execution import function, trusted_evaluator
from pydyn.dynamics._execution_adapters import PhysicalBinding, register
from pydyn.forces.evaluator import ForceEvaluator, _EXECUTION_ORIGINALS
from ._adapter import PyGASForceModel, BiasedForceEvaluator, VIRIAL_ORDER, _RESIDENT_ORIGINALS
from ._geometry import geometry_matches

_EVALUATOR_COMPUTE = BiasedForceEvaluator.compute


def trusted_bias(bias):
    return type(bias) is PyGASForceModel and all(
        function(getattr(bias, name)) is original
        for name, original in _RESIDENT_ORIGINALS.items())


def trusted_biased_evaluator(evaluator):
    return (function(evaluator.compute) is _EVALUATOR_COMPUTE
            and trusted_bias(evaluator.bias) and trusted_evaluator(evaluator.base))


def parallel_sampling_binding(evaluator):
    """Declare the physical route and trajectory-owned bias for lockstep execution."""
    base, bias = evaluator.base, evaluator.bias
    if (function(evaluator.compute) is not _EVALUATOR_COMPUTE or not trusted_bias(bias)
            or type(base) is not ForceEvaluator or any(
                function(getattr(base, name)) is not original
                for name, original in _EXECUTION_ORIGINALS.items())):
        raise TypeError('Overridden sampling evaluator or hook requires ordinary execution')
    return base, bias, bias.runtime


class SamplingBinding(PhysicalBinding):
    implementation = 'Original pyGAS TorchScript forward/backward (dynamic pairs)'
    readback_boundaries = ('dynamic sampling pair count', 'sampling output and commit validation')

    def __init__(self, evaluator):
        super().__init__(evaluator.base)
        self.bias = evaluator.bias
        self.hooks = [self.bias]

    def unsupported(self, sim):
        runtime = self.bias.runtime
        if sim.state.has_extension('spin'):
            return 'Spin sampling remains outside the supported pyGAS domain'
        if runtime.backend == 'eager':
            return 'Eager pyGAS uses Python evaluation'
        if (runtime.config.mode != 'static' or runtime.neighbor_protocol != 'pairs_v1'
                or not isinstance(getattr(runtime.runner, 'model', None), torch.jit.ScriptModule)):
            return 'Native sampling requires a static original pairs_v1 TorchScript artifact'
        return None

    def neighbor_parameters(self, service):
        config = self.bias.runtime.config
        return config.neighbor_rc, config.max_neighbors

    def check_neighbor_service(self, service):
        from pydyn.neighbors.shared import NeighborView
        return type(self.bias.neighbor_list) is NeighborView and self.bias.neighbor_list.service is service

    def native_spec(self, state):
        return {
            'positions': 'positions', 'cell': 'cell', 'pairs': 'side_array',
            'force': 'forces', 'virial': 'virial',
            'output_shapes': {'cv_now': (self.cv_size,), 'bias': (), 'forces': (state.N, 3), 'virial': (9,)},
            'virial_order': VIRIAL_ORDER,
            'stage_labels': {'pairs': 'sampling_pairs', 'handoff': 'sampling_handoff',
                             'model': 'sampling_model', 'validate': 'sampling_validate',
                             'combine': 'bias_addition'},
        }

    @property
    def artifact(self):
        artifact = io.BytesIO()
        torch.jit.save(self.bias.runtime.runner.model, artifact)
        return artifact.getvalue()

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
        runtime = self.bias.runtime
        return (tuple(id(function(getattr(self.bias, name))) for name in _RESIDENT_ORIGINALS),
                runtime.fingerprint, id(runtime.runner.model), runtime.config)

    def model_signature(self):
        return hashlib.sha256(self.artifact).digest()

    def validate(self, execution):
        if not trusted_bias(self.bias):
            raise RuntimeError('Sampling methods changed; call prepare() again')
        if self.bias.runtime.last_step != execution.sim.step_count:
            raise RuntimeError('Native MD and sampling clocks diverged')

    def record_calls(self, delta):
        self.bias.runtime.model_calls += delta

    def publish(self, execution):
        with torch.cuda.stream(torch.cuda.default_stream()):
            values = execution.program.values()
            self.bias.runtime.publish_native_step(execution.program.committed_step, values)
            self.bias._set_results(values)
        self.bias._remember_geometry(execution.sim.state)
        self.bias._active, self.bias._dirty, self.bias._pending = False, False, None

    def publish_boundary(self, execution):
        # Static models refresh geometry without advancing a commit clock.
        if geometry_matches(execution.sim.state, self.bias._geometry):
            return
        execution.validate()
        origin = cp.cuda.get_current_stream()
        cp.cuda.Stream.null.wait_event(origin.record())
        try:
            execution.program.refresh(execution.sim.step_count, execution.sim.time)
        finally:
            origin.wait_event(cp.cuda.Stream.null.record())
            delta = execution.program.force_calls - execution.last_calls
            execution.physical.evaluation_count += delta
            self.record_calls(delta)
            execution.last_calls = execution.program.force_calls
        execution._publish()

    def write_logs(self):
        runtime = self.bias.runtime
        runtime._write_logs(runtime.current)


register(BiasedForceEvaluator, trusted=trusted_biased_evaluator,
         binding=SamplingBinding, hook_type=PyGASForceModel, trusted_hook=trusted_bias,
         parallel=parallel_sampling_binding)
