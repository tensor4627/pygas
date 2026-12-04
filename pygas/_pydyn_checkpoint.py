"""Lossless PyDyn restart with native component state in one atomic file."""
from __future__ import annotations

from collections.abc import Mapping
import json
import math
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

import cupy as cp
import numpy as np
import torch
from pydyn.checkpoint import collect_component_state, restore_component_state
from pydyn.forces import LinearCombinationForceModel
from pydyn.state import State, NHThermostatExtension, MTTKBarostatExtension


_EXTENSIONS = {"nh_thermostat": NHThermostatExtension, "mttk_barostat": MTTKBarostatExtension}
_STATE_FIELDS = ("r", "p", "m", "box", "atomic_number", "pbc")
_SCHEMA = "pygas-pydyn-checkpoint-v1"
_LEGACY_SCHEMA = "pydyn-pygas-pair-v1"


def _cpu(value):
    if isinstance(value, cp.ndarray):
        return torch.from_numpy(cp.asnumpy(value))
    if isinstance(value, np.ndarray):
        return torch.from_numpy(value.copy())
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, dict):
        return {key: _cpu(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return type(value)(_cpu(item) for item in value)
    if value is None or isinstance(value, (str, bool, int, float)):
        return value
    raise TypeError(f"Unsupported checkpoint value: {type(value).__name__}")


def _arrays(value, convert):
    if isinstance(value, torch.Tensor):
        return convert(value.numpy())
    if isinstance(value, dict):
        return {key: _arrays(item, convert) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return type(value)(_arrays(item, convert) for item in value)
    return value


def _describe(value):
    if value is None or isinstance(value, (str, bool, int, float)):
        return value
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, (cp.ndarray, np.ndarray)):
        return _cpu(value).tolist()
    if isinstance(value, Mapping):
        return {str(key): _describe(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [_describe(item) for item in value]
    module = type(value).__module__
    if not module.startswith("pydyn.") or not hasattr(value, "__dict__"):
        raise TypeError(f"Unsupported restart configuration: {type(value).__name__}")
    return {"type": module + "." + type(value).__qualname__,
            "parameters": {key: _describe(item) for key, item in vars(value).items()
                           if key not in ("force_evaluator", "op_list", "_force_plan", "_force_plan_signature")}}


def _signature(sim, physical_id, biases):
    if not isinstance(physical_id, str) or not physical_id:
        raise ValueError("physical_id must identify the physical potential and its parameters/hash")
    bias_ids = {id(bias): bias.runtime.fingerprint for bias in biases}

    def describe_provider(model):
        descriptor = {"type": type(model).__module__ + "." + type(model).__qualname__}
        if isinstance(model, LinearCombinationForceModel):
            descriptor["components"] = [
                [name, model.weights[name], describe_provider(provider)]
                for name, provider in model.components.items()
            ]
        elif id(model) in bias_ids:
            descriptor["fingerprint"] = bias_ids[id(model)]
        return descriptor

    routes = []
    for operator, _ in sim.ensemble.op_list:
        evaluator = getattr(operator, "force_evaluator", None)
        properties = getattr(operator, "required_properties", ())
        routes.append([[name, describe_provider(evaluator.registry.model_for(name))]
                       for name in properties] if evaluator is not None else [])
    return {"physical_id": physical_id, "dt": sim.dt,
            "ensemble": _describe(sim.ensemble), "context": _describe(sim.context),
            "operators": [[_describe(op), fraction] for op, fraction in sim.ensemble.op_list],
            "force_routes": routes}


def _sampling_hooks(sim):
    from .pydyn import PyGASForceModel

    biases = [hook for hook in sim.hooks if isinstance(hook, PyGASForceModel)]
    if not biases:
        raise ValueError("A PyDyn sampling checkpoint requires at least one pyGAS hook")
    return biases


def save_checkpoint(sim, path, *, physical_id):
    """Atomically save exact FP64 MD state and all hooked sampling states."""
    biases = _sampling_hooks(sim)
    components = collect_component_state(sim)
    signature = _signature(sim, physical_id, biases)
    extensions = {}
    for name, extension in sim.state.iter_extensions():
        if name not in _EXTENSIONS or type(extension) is not _EXTENSIONS[name]:
            raise TypeError(f"Exact restart does not support extension {name}")
        extensions[name] = _cpu(vars(extension))
    md = {"schema": _SCHEMA, "signature": signature,
          "state": {key: _cpu(getattr(sim.state, key)) for key in _STATE_FIELDS},
          "extensions": extensions, "components": _cpu(components)}
    target = Path(path).resolve()
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with NamedTemporaryFile(dir=target.parent, prefix=f".{target.name}.", delete=False) as handle:
            temporary = Path(handle.name)
            torch.save(md, handle)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, target)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
    return target


def load_checkpoint(sim, path, *, physical_id):
    """Restore a fresh configured simulation with no initializer or force evaluation."""
    biases = _sampling_hooks(sim)
    if (sim._initialized or sim._failed or sim._execution_plan is not None or sim.initializer
            or any(bias.runtime.last_step != -1 for bias in biases)):
        raise ValueError("Restore requires a fresh simulation and sampling hooks, with initializer=[]")
    for bias in biases:
        bias.validate(sim)
    with Path(path).open("rb") as handle:
        if handle.peek(64).lstrip().startswith(b"{"):
            manifest = json.load(handle)
            if isinstance(manifest, dict) and manifest.get("schema") == _LEGACY_SCHEMA:
                raise ValueError(
                    f"Legacy paired checkpoint ({_LEGACY_SCHEMA}). Restore its manifest and "
                    "companion files with the original matching sampling environment and loader, "
                    "for example pydyn.bias.load_checkpoint(sim, bias, path, physical_id=...)."
                )
            raise ValueError("Unknown pyGAS PyDyn checkpoint schema")
        md = torch.load(handle, map_location="cpu", weights_only=True)
    if not isinstance(md, dict) or md.get("schema") != _SCHEMA:
        raise ValueError("Unknown pyGAS PyDyn checkpoint schema")
    if md["signature"] != _signature(sim, physical_id, biases):
        raise ValueError("MD integrator, potential, timestep or context mismatch")
    components = _arrays(md["components"], np.asarray)
    step, time = components["clock"]["step"], components["clock"]["time"]
    if type(step) is not int or step < 0 or type(time) not in (int, float) or not math.isfinite(time) or time < 0:
        raise ValueError("Invalid full-step MD clock")
    restored = State(**_arrays(md["state"], cp.asarray))
    for name, values in md["extensions"].items():
        if name not in _EXTENSIONS:
            raise ValueError(f"Unknown restart extension: {name}")
        restored.register_extension(_EXTENSIONS[name](**_arrays(values, cp.asarray)), name=name)
    sim.state, sim.step_count, sim.time = restored, step, time
    try:
        sim._resolve_conditions()
        restore_component_state(sim, components)
        if any(bias.runtime.last_step != step for bias in biases):
            raise ValueError("MD and sampling checkpoint steps differ")
    except BaseException as error:
        sim._hook_error(error)
        raise
    return sim
