"""Optional bias provider and simulation hook for PyDyn."""
from __future__ import annotations

import math
import numpy as np
import torch

try:
    import cupy as cp
    from pydyn.constraints import RemoveCOMMomentum
    from pydyn.dynamics.ensembles.npt import MTTKNPT
    from pydyn.dynamics.ensembles.nvt import NVTBerendsen, NVTNoseHoover
    from pydyn.dynamics.ensembles.verlet import VelocityVerlet
    from pydyn.dynamics.hooks import SimulationHook
    from pydyn.forces import ForceEvaluator, LinearCombinationForceModel
    from pydyn.forces.ml import cupy_to_torch, torch_to_cupy
    from pydyn.forces.properties import FORCES, POTENTIAL_ENERGY, VIRIAL
    from pydyn.neighbors import NeighborRequest
    from pydyn.neighbors.shared import NeighborView
    from pydyn.plugins import ForcePlugin
    from ._pydyn_checkpoint import load_checkpoint, save_checkpoint
except ImportError as error:
    raise ImportError(
        "pygas.pydyn requires separately installed PyDyn and CuPy in a CUDA environment. "
        "Use a PyDyn build with force composition, simulation hooks and component checkpoints."
    ) from error

try:
    from pydyn._geometry_equal import contiguous_geometry_equal
except ImportError as error:
    if error.name != "pydyn._geometry_equal":
        raise
    contiguous_geometry_equal = None

from pygas.runtime import BiasRuntime, SamplingConfig


__all__ = ["PyGASForceModel", "save_checkpoint", "load_checkpoint"]
_VIRIAL_ORDER = (0, 3, 4, 6, 1, 5, 7, 8, 2)


class PyGASForceModel(ForcePlugin, SimulationHook):
    """Add a pyGAS bias through PyDyn's force composition and step hooks.

    Put this instance inside a LinearCombinationForceModel and in Simulation.hooks.
    Each instance owns the sampling history for one simulation.
    """
    name = "pygas"
    version = "1.0"
    description = "Explicit-state pyGAS bias"
    implemented_properties = [POTENTIAL_ENERGY, FORCES, VIRIAL]
    cache_state_fields = frozenset({"r", "box", "atomic_number", "pbc"})
    cache_context_fields = frozenset()
    geometry_only = True

    def __init__(self, artifact, config: SamplingConfig, neighbor_list, *, device="cuda", log_dir=None,
                 debug_neighbor_checks=False, backend=None):
        super().__init__()
        if torch.device(device).type != "cuda" or not torch.cuda.is_available():
            raise RuntimeError("The PyDyn bridge requires real CuPy/PyTorch CUDA")
        self.runtime = BiasRuntime(artifact, config, device=device, log_dir=log_dir, backend=backend)
        self.neighbor_list = neighbor_list
        if type(debug_neighbor_checks) is not bool:
            raise TypeError('debug_neighbor_checks must be bool')
        self.debug_neighbor_checks = debug_neighbor_checks
        self._expected_numbers = None
        self._checked_inputs = False
        cutoff = getattr(neighbor_list, "rc", getattr(neighbor_list, "cutoff", None))
        if cutoff is None or not math.isclose(float(cutoff), config.neighbor_rc, rel_tol=0, abs_tol=1e-12):
            raise ValueError("Sampling neighbor cutoff must equal the declared neighbor_rc")
        self._sim = None
        self._active = False
        self._dirty = False
        self._pending = None
        self._geometry = None
        self._restore_p = None
        self._failed = False
        self._packet_step = -1
        self._owned_evaluators = ()

    def validate(self, sim=None):
        if sim is None:
            return True  # ForcePlugin factory validation precedes Simulation binding.
        if type(sim.ensemble) not in (VelocityVerlet, NVTNoseHoover, NVTBerendsen, MTTKNPT):
            raise TypeError("pyGAS supports the built-in non-spin NVE/NVT/MTTK NPT ensembles")
        if not math.isfinite(sim.dt) or sim.dt <= 0:
            raise ValueError("pyGAS requires a finite positive constant timestep")
        if sim.updaters:
            raise ValueError("Biased dynamics does not yet support embedded state updaters")
        if any(type(item) is not RemoveCOMMomentum for item in sim.context.constraints):
            raise TypeError("Only momentum-only RemoveCOMMomentum constraints are supported")
        if self._sim is not None and self._sim is not sim:
            raise ValueError("A pyGAS runtime cannot be shared between simulations")
        if sum(hook is self for hook in sim.hooks) != 1:
            raise ValueError("Register this bias instance exactly once in Simulation.hooks")
        evaluators = []
        for op, _ in sim.ensemble.op_list:
            properties = [name for name in getattr(op, "required_properties", ())
                          if name in self.implemented_properties]
            if not properties:
                continue
            evaluator = getattr(op, "force_evaluator", None)
            if not isinstance(evaluator, ForceEvaluator) or any(
                    not _contains_provider(evaluator.registry.model_for(name), self) for name in properties):
                raise ValueError("Every force-consuming operator must route through this bias provider")
            if not any(item is evaluator for item in evaluators):
                evaluators.append(evaluator)
        if not evaluators:
            raise ValueError("No operator consumes this bias provider")
        self._owned_evaluators = tuple(evaluators)

    def force_evaluators(self):
        return self._owned_evaluators

    def state_dict(self, state, conditions):
        """Export the committed sampling state and force packet for PyDyn."""
        if (self._sim is None or state is not self._sim.state or self._failed
                or self._active or self._pending is not None
                or self.runtime.last_step != self._sim.step_count):
            raise RuntimeError("Bias checkpoint requires a complete successful MD step")
        if self._sim.dt != self._dt:
            raise ValueError("Changing timestep during biased MD is unsupported")
        self._assert_geometry(state)
        self._check_geometry(state)
        payload = self.runtime.state_dict()
        for name in ("state", "current"):
            payload[name] = {key: value.numpy() for key, value in payload[name].items()}
        return payload

    def load_state_dict(self, payload, state, conditions):
        """Restore a fresh hook and republish its force packet on initialization."""
        if self._sim is not None or self._failed or self.runtime.last_step != -1:
            raise ValueError("Bias restore requires a fresh configured provider")
        self._check_geometry(state)
        payload = dict(payload)
        for name in ("state", "current"):
            if not all(isinstance(value, np.ndarray) for value in payload[name].values()):
                raise TypeError("PyDyn sampling checkpoint values must be host arrays")
            payload[name] = {key: torch.from_numpy(value) for key, value in payload[name].items()}
        self.runtime.load_state_dict(payload)
        self._restore_p = state.p.copy()

    def cache_parameter_key(self):
        # The old-history force remains valid across commit and the next first
        # half kick. A geometry event invalidates it even for zero displacement.
        return self._packet_step

    def neighbor_request(self):
        return NeighborRequest(self.runtime.config.neighbor_rc, "full", image_mode="minimum",
                               max_neighbors=self.runtime.config.max_neighbors)

    def on_initialize(self, sim):
        self._sim = sim
        self._dt = sim.dt
        if self._restore_p is not None:
            # RemoveCOMMomentum during setup must not alter a saved full-step momentum.
            sim.state.p = self._restore_p.copy()
            self._restore_p = None
        self._check_geometry(sim.state)
        if self.runtime.last_step >= 0:
            if sim.step_count != self.runtime.last_step:
                raise ValueError("MD and sampling checkpoint steps differ")
            self._packet_step = self.runtime.last_step
            self._set_results(self.runtime.current)
            self._remember_geometry(sim.state)
        else:
            if sim.step_count != 0:
                raise ValueError("A nonzero start step needs a complete sampling checkpoint")
            evaluation = self._evaluate(sim.state, step=0)
            self.runtime.commit(evaluation)

    def before_step(self, sim):
        if self._failed:
            raise RuntimeError("Failed bias runtime cannot continue; restore a complete checkpoint")
        if sim.step_count != self.runtime.last_step:
            raise ValueError("MD and sampling clocks diverged")
        if sim.dt != getattr(self, "_dt", sim.dt):
            raise ValueError("Changing timestep during biased MD is unsupported")
        self._dt = sim.dt
        self._assert_geometry(sim.state)
        self._active, self._dirty, self._pending = True, False, None

    def geometry_changed(self, state, context, fields):
        if not self._active or state is not self._sim.state:
            raise RuntimeError("Geometry notification outside an active integration step")
        if self._pending is not None:
            raise RuntimeError("Multiple force/geometry stages in one MD step are unsupported")
        # Coalesce PositionOp + BoxOp. Do not evaluate an intermediate NPT box.
        self._dirty = True
        self._packet_step = self._sim.step_count + 1

    def after_step(self, sim):
        if self._pending is None or self._dirty:
            raise RuntimeError("No final-geometry bias evaluation was produced for this step")
        self._assert_geometry(sim.state)
        if self._pending.step != sim.step_count:
            raise ValueError("Candidate bias step differs from the completed MD step")
        self.runtime.commit(self._pending)
        self._active, self._pending = False, None

    def on_error(self, sim, error):
        self._pending = None
        self._active = False
        self._failed = True

    def _check_geometry(self, state, *, checked_neighbors=False):
        cfg = self.runtime.config
        if state.r.dtype != cp.float64 or state.box.dtype != cp.float64:
            raise ValueError("PyDyn sampling geometry must be float64")
        if state.r.device.id != torch.cuda.current_device() or state.r.device.id != self.runtime.state[next(iter(self.runtime.state))].device.index:
            raise ValueError("CuPy state and pyGAS runtime must use the same current CUDA device")
        if self._expected_numbers is None:
            self._expected_numbers = cp.asarray(cfg.atomic_numbers, dtype=cp.int64)
        if state.N != len(cfg.atomic_numbers) or not bool(cp.array_equal(state.atomic_number, self._expected_numbers)):
            raise ValueError("Atom count/order/species differs from SamplingConfig")
        if checked_neighbors:
            return  # The exact built-in view checks current PBC/cell/images below.
        if not bool(cp.all(cp.asarray(state.pbc))) or cp.asarray(state.pbc).shape != (3,):
            raise ValueError("pyGAS ABI v1 bridge requires full three-dimensional PBC")
        box = state.box
        if box.shape != (3, 3) or not bool(cp.isfinite(box).all()):
            raise ValueError("Invalid periodic cell")
        volume = float(cp.linalg.det(box))
        areas = cp.linalg.norm(cp.cross(box[[1, 2, 0]], box[[2, 0, 1]]), axis=1)
        if volume <= 0 or bool(cp.any(areas <= 0)) or bool(cp.any(volume / areas <= 2 * cfg.neighbor_rc)):
            raise ValueError("ABI v1 requires a right-handed cell with all heights > 2 * neighbor_rc")

    def _remember_geometry(self, state):
        self._geometry = (state.r.copy(), state.box.copy())

    def _assert_geometry(self, state):
        if not _geometry_matches(state, self._geometry):
            raise ValueError("Geometry changed without a supported integration notification")

    def _inputs(self, state):
        self._checked_inputs = False
        masked = self.runtime.neighbor_protocol == "masked_pairs_v1"
        find_pairs = None
        if not self.debug_neighbor_checks and type(self.neighbor_list) is NeighborView:
            if getattr(self.neighbor_list, "_request", None) == self.neighbor_request():
                method = "find_masked_pairs" if masked else "find_minimum_pairs"
                find_pairs = getattr(self.neighbor_list, method, None)
        checked = callable(find_pairs)
        if masked and not checked:
            raise ValueError("masked_pairs_v1 requires the checked shared neighbor view")
        self._check_geometry(state, checked_neighbors=checked)
        # The existing native neighbor kernel uses CUDA's default stream. Isolate
        # that boundary; DLPack handles Torch/CuPy ownership for all other transfers.
        cp.cuda.get_current_stream().synchronize()
        with cp.cuda.Stream.null:
            if checked:
                pairs = find_pairs(state)
            else:
                idx_i, idx_j, offsets = self.neighbor_list.find_neighbor(state)
        cp.cuda.Stream.null.synchronize()
        if checked:
            self._checked_inputs = True
            if masked:
                return (cupy_to_torch(state.r), cupy_to_torch(state.box),
                        *(cupy_to_torch(a) for a in pairs))
            return cupy_to_torch(state.r), cupy_to_torch(state.box), cupy_to_torch(pairs)
        edges = torch.stack((cupy_to_torch(idx_i), cupy_to_torch(idx_j)), dim=1).to(torch.int64)
        pos = cupy_to_torch(state.r)
        cell = cupy_to_torch(state.box)
        if edges.numel():
            # Canonical ordering makes replay independent of atomic cell-list insertion order.
            order = torch.argsort(edges[:, 0] * state.N + edges[:, 1])
            edges = edges[order]
            if bool((edges[1:] == edges[:-1]).all(dim=1).any()):
                raise ValueError("Duplicate/multiple-image edges are not representable by ABI v1")
            delta = pos[edges[:, 1]] - pos[edges[:, 0]]
            inv = torch.linalg.inv(cell)
            shifts = torch.round(cupy_to_torch(offsets).to(torch.float64)[order] @ inv)
            selected = torch.round(delta @ inv)
            if not torch.equal(shifts, -selected):
                raise ValueError("Neighbor images differ from pyGAS minimum-image convention")
        return pos, cell, edges

    def _set_results(self, values):
        device = values["virial"].device
        stream = torch.cuda.current_stream(device).cuda_stream if device.type == "cuda" else None
        virial_order = getattr(self, "_virial_order", None)
        if (virial_order is None or virial_order.device != device
                or getattr(self, "_virial_order_stream", None) != stream):
            virial_order = torch.tensor(_VIRIAL_ORDER, device=device)
            self._virial_order = virial_order
            self._virial_order_stream = stream
        virial = values["virial"][virial_order].reshape(3, 3)
        shared = _grouped_outputs((values["bias"], values["forces"], virial))
        if shared is not None:
            self.results = dict(zip((POTENTIAL_ENERGY, FORCES, VIRIAL), shared))
            return
        self.results = {POTENTIAL_ENERGY: torch_to_cupy(values["bias"]),
                        FORCES: torch_to_cupy(values["forces"]),
                        VIRIAL: torch_to_cupy(virial)}

    def _evaluate(self, state, step):
        inputs = self._inputs(state)
        evaluate = self.runtime._evaluate_prevalidated if self._checked_inputs else self.runtime.evaluate
        if self.runtime.neighbor_protocol == "masked_pairs_v1":
            evaluate = self.runtime._evaluate_masked_prevalidated
        evaluation = evaluate(*inputs, step=step)
        self._packet_step = step
        self._set_results(evaluation.values)
        self._remember_geometry(state)
        return evaluation

    def compute(self, state, context, properties=None):
        requested = self.resolve_properties(properties)
        if set(requested).difference(self.implemented_properties):
            raise ValueError("pyGAS provides only additive energy, forces and virial")
        if self._sim is None or self._failed:
            raise RuntimeError("Initialize a hooked Simulation before requesting bias properties")
        if state is not self._sim.state:
            raise ValueError("Use BiasRuntime.evaluate for independent frozen-geometry probes")
        if not requested:
            return
        if self._dirty:
            self._pending = self._evaluate(state, self._sim.step_count + 1)
            self._dirty = False
        else:
            self._assert_geometry(state)
            self._check_geometry(state)
            if any(name not in self.results for name in requested):
                values = self._pending.values if self._pending is not None else self.runtime.current
                self._set_results(values)


def _contains_provider(model, target):
    if model is target:
        return True
    return isinstance(model, LinearCombinationForceModel) and any(
        _contains_provider(child, target) for child in model.components.values())


def _geometry_matches(state, snapshot):
    if snapshot is None:
        return False
    arrays = (state.r, snapshot[0], state.box, snapshot[1])
    device = cp.cuda.runtime.getDevice()
    if (contiguous_geometry_equal is not None
            and all(type(array) is cp.ndarray and array.dtype == cp.float64
            and array.flags.c_contiguous and array.device.id == device for array in arrays)
            and state.r.shape == snapshot[0].shape
            and state.r.ndim == 2 and state.r.shape[1] == 3
            and state.box.shape == snapshot[1].shape == (3, 3)):
        return contiguous_geometry_equal(*arrays)
    return (bool(cp.array_equal(state.r, snapshot[0]))
            and bool(cp.array_equal(state.box, snapshot[1])))


def _grouped_outputs(values):
    """Share three owned tensors after one producer-to-consumer CUDA dependency."""
    device = values[0].device
    if (device.type != "cuda" or device.index != cp.cuda.runtime.getDevice()
            or device.index != torch.cuda.current_device()
            or any(type(value) is not torch.Tensor or value.device != device
                   or value.dtype != torch.float64 or value.layout != torch.strided
                   or not value.is_contiguous() or value.is_conj() or value.is_neg()
                   for value in values)):
        return None
    producer = torch.cuda.current_stream(device)
    consumer = cp.cuda.get_current_stream()
    if producer.cuda_stream != consumer.ptr:
        event = producer.record_event()
        torch.cuda.ExternalStream(consumer.ptr, device=device).wait_event(event)
    # Each capsule retains its own Torch storage after the shared wait.
    return tuple(cp.from_dlpack(torch.utils.dlpack.to_dlpack(value.detach())) for value in values)


# An older host still supports the checked force provider and Python hook.
try:
    import pydyn.dynamics.resident_api as _resident_api
except ModuleNotFoundError as error:
    if error.name != "pydyn.dynamics.resident_api":
        raise
else:
    if getattr(_resident_api, "RESIDENT_API_VERSION", None) == 1:
        from . import _pydyn_resident  # noqa: F401
