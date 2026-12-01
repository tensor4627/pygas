"""In-process construction of models from saved pyGAS graphs."""

from __future__ import annotations

import ast
import hashlib
import linecache
import sys
import threading
import types
import weakref
from pathlib import Path
from typing import Any

import torch
from ase import Atoms
from ase.io import read

from pygas.tools.catalog import build_catalog
from pygas.tools.graph_workflow import _render_model, load_workflow_yaml, normalized_graph, validate_graph

_generated = weakref.WeakValueDictionary()
_generation_lock = threading.RLock()


def _remove_generated(module: types.ModuleType) -> None:
    with _generation_lock:
        if sys.modules.get(module.__name__) is module:
            sys.modules.pop(module.__name__, None)
            linecache.cache.pop(module.__file__, None)


def _generated_class(class_name: str, model_source: str) -> type[torch.nn.Module]:
    source = "import numpy as np\nimport torch\nfrom pygas.base import *\n\n" + model_source
    key = "_pygas_graph_" + hashlib.sha256(source.encode("utf-8")).hexdigest()
    with _generation_lock:
        cached = _generated.get(key)
        if cached is not None:
            return cached
        module = types.ModuleType(key)
        filename = module.__file__ = f"<{key}>"
        # TorchScript and inspect need the source even when the caller creates no files.
        linecache.cache[filename] = (len(source), None, source.splitlines(keepends=True), filename)
        sys.modules[key] = module
        try:
            exec(compile(source, filename, "exec"), module.__dict__)
        except BaseException:
            _remove_generated(module)
            raise
        cls = module.__dict__.pop(class_name)
        _generated[key] = cls
        weakref.finalize(cls, _remove_generated, module)
        return cls


class _DependencyPaths(ast.NodeTransformer):
    def __init__(self, paths: dict[Path, str]) -> None:
        self.paths = paths
        self.changed = False

    def visit_Constant(self, node: ast.Constant) -> ast.Constant:
        if isinstance(node.value, str) and node.value:
            filename = self.paths.get(Path(node.value))
            if filename is not None:
                self.changed = True
                return ast.copy_location(ast.Constant(value=filename), node)
        return node


def _bind_graph_paths(graph: dict[str, Any], source_dir: Path) -> None:
    dependencies = graph["settings"].get("dependencies", [])
    if not isinstance(dependencies, list) or any(not isinstance(path, str) for path in dependencies):
        raise ValueError("settings.dependencies must be a list of file paths relative to the YAML directory")
    paths = {Path(path): str((source_dir / path).resolve()) for path in dependencies}
    for node in graph["nodes"]:
        if node["kind"] not in {"neighbor", "switch", "cv", "bias"}:
            continue
        params = node.setdefault("params", {})
        if node.get("class_name") == "EnvSim":
            reference = params.setdefault("ref_path", "'EnvSimReferences.xyz'")
            try:
                filename = ast.literal_eval(str(reference))
            except (ValueError, SyntaxError):
                if not paths:
                    raise ValueError(
                        "Dynamic EnvSim.ref_path requires the reference file in settings.dependencies"
                    ) from None
            else:
                if isinstance(filename, str):
                    params["ref_path"] = repr(str((source_dir / filename).resolve()))
        for name, expression in params.items():
            if not paths or not isinstance(expression, str) or not expression.strip():
                continue
            try:
                tree = ast.parse(expression.strip(), mode="eval")
            except SyntaxError:
                # The shared renderer also accepts compact comma-separated tensor values.
                continue
            replacement = _DependencyPaths(paths)
            tree = replacement.visit(tree)
            if replacement.changed:
                params[name] = ast.unparse(tree)


def build_model(
    workflow: torch.nn.Module | dict[str, Any] | str | Path,
    *,
    atoms: Atoms | str | Path | None = None,
    device: torch.device | str | None = None,
) -> torch.nn.Module:
    """Build a trusted workflow as a live model without scripting or writing artifacts.

    Relative literal paths in settings.dependencies and EnvSim's reference path
    resolve from the YAML's directory, or the calling directory for a mapping.
    An explicit ASE structure overrides settings.atoms_path. Existing nn.Module
    objects are returned unchanged.
    """
    if isinstance(workflow, torch.nn.Module):
        return workflow
    source_dir = Path.cwd()
    if isinstance(workflow, (str, Path)):
        path = Path(workflow).resolve()
        source_dir = path.parent
        graph = load_workflow_yaml(path)
    else:
        graph = normalized_graph(workflow)
    settings = graph["settings"]
    if atoms is None:
        filename = settings.get("atoms_path")
        if not filename:
            raise ValueError("Provide atoms or set settings.atoms_path in the workflow.")
        atoms = source_dir / filename
    if not isinstance(atoms, Atoms):
        atoms = read(atoms)
    if device is not None:
        settings["device_expr"] = f"torch.device({str(torch.device(device))!r})"
    catalog = build_catalog()
    plan = validate_graph(graph, catalog, validate_deployment=False)
    _bind_graph_paths(graph, source_dir)
    class_name, source = _render_model(graph, catalog, plan)
    cls = _generated_class(class_name, source)
    namespace = sys.modules[cls.__module__]
    return cls(atoms).to(device=namespace.device, dtype=namespace.dtype).eval()
