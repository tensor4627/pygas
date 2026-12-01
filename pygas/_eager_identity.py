"""Fingerprint immutable Python models without using files or TorchScript."""

from collections.abc import Mapping
import dis
import enum
import functools
import hashlib
import json
import marshal
from pathlib import PurePath
import sys
import types

import numpy as np
import torch


class EagerModelIdentityError(TypeError):
    """An eager model may run, but its checkpoint identity is unavailable."""


def _name(value):
    return [value.__module__, value.__qualname__]


def _normalized_code(code):
    return code.replace(co_filename="", co_firstlineno=1, co_consts=tuple(
        _normalized_code(value) if isinstance(value, types.CodeType) else value
        for value in code.co_consts
    ))


def _global_references(code, references):
    instructions = list(dis.get_instructions(code))
    for index, instruction in enumerate(instructions):
        if instruction.opname not in ("LOAD_GLOBAL", "LOAD_NAME"):
            continue
        path = []
        for follow in instructions[index + 1:]:
            if follow.opname not in ("LOAD_ATTR", "LOAD_METHOD"):
                break
            path.append(follow.argval)
        references.setdefault(instruction.argval, set()).add(tuple(path))
    for value in code.co_consts:
        if isinstance(value, types.CodeType):
            _global_references(value, references)


def _dependency(module_name):
    root = module_name.split(".", 1)[0]
    return [module_name, getattr(sys.modules.get(root), "__version__", None)]


def _external_module(module_name):
    return module_name.split(".", 1)[0] in (sys.stdlib_module_names | {"torch", "numpy"})


class _ModelIdentity:
    def __init__(self):
        self.active = {}

    def describe(self, value):
        identifier = id(value)
        if identifier in self.active:
            return ["reference", self.active[identifier]]
        self.active[identifier] = len(self.active)
        try:
            return self._describe(value)
        finally:
            del self.active[identifier]

    def _describe(self, value):
        kind = type(value)
        if value is None or kind in (bool, int, float, complex, str, bytes, range):
            return [kind.__name__, repr(value)]
        if kind is slice:
            return ["slice", *(self.describe(item) for item in (value.start, value.stop, value.step))]
        if isinstance(value, PurePath):
            return ["path", _name(kind), value.as_posix()]
        if kind is torch.Tensor or kind is torch.nn.Parameter:
            if value.layout != torch.strided or value.is_quantized:
                raise EagerModelIdentityError("Eager model fingerprints require dense, non-quantized model tensors")
            tensor = value.detach().cpu().resolve_conj().resolve_neg().contiguous()
            binary = tensor.reshape(-1).view(torch.uint8).numpy().tobytes()
            return [kind.__name__, str(tensor.dtype), list(tensor.shape), list(value.stride()),
                    value.storage_offset(), value.is_conj(), value.is_neg(), value.requires_grad,
                    hashlib.sha256(binary).hexdigest()]
        if isinstance(value, (np.ndarray, np.generic)) and not value.dtype.hasobject:
            return ["numpy", str(value.dtype), list(value.shape), list(value.strides),
                    hashlib.sha256(value.tobytes()).hexdigest()]
        if isinstance(value, np.dtype):
            return ["numpy dtype", str(value)]
        if kind in (torch.dtype, torch.device, torch.layout, torch.memory_format):
            return [kind.__name__, str(value)]
        if isinstance(value, enum.Enum):
            return ["enum", _name(kind), value.name, self.describe(value.value)]
        if isinstance(value, Mapping):
            return ["mapping", _name(kind), [[self.describe(k), self.describe(v)] for k, v in value.items()]]
        if isinstance(value, (list, tuple)):
            return ["sequence", _name(kind), [self.describe(item) for item in value]]
        if isinstance(value, (set, frozenset)):
            return ["set", _name(kind), sorted(json.dumps(self.describe(item)) for item in value)]
        if isinstance(value, types.ModuleType):
            return ["module", _dependency(value.__name__)]
        if isinstance(value, types.BuiltinFunctionType):
            return ["builtin", _name(value)]
        if isinstance(value, functools.partial):
            return ["partial", self.describe(value.func), self.describe(value.args), self.describe(value.keywords)]
        if isinstance(value, types.MethodType):
            return ["method", self.describe(value.__func__), self.describe(value.__self__)]
        if isinstance(value, (classmethod, staticmethod)):
            return [kind.__name__, self.describe(value.__func__)]
        if isinstance(value, property):
            return ["property", *(self.describe(method) for method in (value.fget, value.fset, value.fdel))]
        if isinstance(value, types.FunctionType):
            code = value.__code__
            closure = [] if value.__closure__ is None else [
                self.describe(cell.cell_contents) for cell in value.__closure__
            ]
            references = {}
            _global_references(code, references)
            return ["function", _name(value), hashlib.sha256(marshal.dumps(_normalized_code(code))).hexdigest(),
                    self.describe(value.__defaults__), self.describe(value.__kwdefaults__), closure,
                    [[name, self._describe_global(value.__globals__[name], references[name])]
                     for name in sorted(references.keys() & value.__globals__.keys())]]
        if isinstance(value, type):
            module = value.__module__
            if _external_module(module):
                return ["external class", _name(value), _dependency(module)]
            return ["class", _name(value), [self.describe(base) for base in value.__bases__], [
                [name, self.describe(item)] for name, item in vars(value).items()
                if name not in ("__dict__", "__weakref__", "__module__", "__doc__", "__annotations__")
            ]]
        if hasattr(value, "__dict__"):
            return ["object", self.describe(kind), self.describe(vars(value))]
        raise EagerModelIdentityError(f"Cannot fingerprint eager sampling model attribute of type {kind.__qualname__}")

    def _describe_global(self, value, paths):
        if isinstance(value, types.ModuleType) and not _external_module(value.__name__):
            attributes = []
            for path in sorted(paths):
                bound = value
                for name in path:
                    if not isinstance(bound, types.ModuleType) or name not in vars(bound):
                        break
                    bound = vars(bound)[name]
                if bound is not value:
                    attributes.append([path, self.describe(bound)])
            return ["module", _dependency(value.__name__), attributes]
        return self.describe(value)


def eager_model_digest(model):
    identity = ["pygas-eager-model-v1", sys.implementation.cache_tag, str(torch.__version__),
                str(torch.get_default_dtype()),
                _ModelIdentity().describe(model)]
    return hashlib.sha256(json.dumps(identity, separators=(",", ":")).encode()).hexdigest()
