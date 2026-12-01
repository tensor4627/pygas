"""Build the graph's component catalog from canonical scientific sources."""

from __future__ import annotations

import ast
import re
from pathlib import Path
from typing import Any

from pygas.resources import INSTALL_ROOT


EXCLUDED_CV = {"CV", "SwitchBaseCV"}
EXCLUDED_BIAS = {"Bias"}
EXCLUDED_SWITCH = {"GASSwitch"}
EXCLUDED_NEIGHBOR = set()


FORWARD_ARG_MAP = {
    "pcvector": "pcvector",
    "side_vector": "pcvector",
    "side_array": "filtered_side_array",
    "pos": "pos",
    "positions": "pos",
    "coords": "pos",
    "cell": "cell",
    "lattice": "cell",
    "edge_index": "filtered_side_array",
}

# Static CV output dimensions used by the graph compiler. ``None`` means that
# the class returns an atom-/edge-dependent tensor and must be reduced (or have
# an explicit positive ``output_size`` recorded on the graph node) before it is
# collected into the fixed-length GPUMD ABI vector.
CV_OUTPUT_SIZES: dict[str, int | None] = {
    "CellParam6d": 6,
    "CoordNum": None,
    "EnvSim": None,
    "GeoCenter": 3,
    "GroupVector": None,
    "NEPDescriptor3b": None,
    "NEPDescriptor3bOptimized": None,
    "PairEntropy": 1,
    "PairwiseDistanceMean": 1,
    "PeriodicTorsion": 1,
    "Q4": None,
    "Q6": None,
    "Tetrahedral": None,
    "Torsion": 1,
    "Volume": 1,
    "ZoneSelect": None,
}


def _extract_params(source: str, init_func: ast.FunctionDef) -> list[dict[str, Any]]:
    args = [a for a in init_func.args.args if a.arg != "self"]
    arg_names = [a.arg for a in args]
    defaults = init_func.args.defaults
    no_default = len(arg_names) - len(defaults)
    default_map: dict[str, str] = {}
    for i, default_node in enumerate(defaults):
        name = arg_names[no_default + i]
        seg = ast.get_source_segment(source, default_node)
        default_map[name] = seg if seg else ""
    params = []
    for a in args:
        name = a.arg
        ann = ast.get_source_segment(source, a.annotation) if a.annotation else ""
        ann = ann or ""
        is_module_param = (
            name in {"switch_func", "cv"}
            or "Module" in ann
            or ann.endswith("CV")
        )
        type_hint = "expr"
        ann_lower = ann.lower()
        dflt = default_map.get(name, "").strip()
        if name == "n_atoms":
            type_hint = "int"
        elif "tensor" in ann_lower:
            type_hint = "tensor"
        elif "int" in ann_lower or "long" in ann_lower:
            type_hint = "int"
        elif "float" in ann_lower or "double" in ann_lower:
            type_hint = "float"
        elif dflt.startswith("torch.tensor"):
            type_hint = "tensor"
        elif re.fullmatch(r"[-+]?\d+", dflt):
            type_hint = "int"
        elif re.fullmatch(r"[-+]?\d+(\.\d+)?([eE][-+]?\d+)?", dflt):
            type_hint = "float"

        params.append(
            {
                "name": name,
                "default": default_map.get(name, ""),
                "required": name not in default_map,
                "annotation": ann,
                "is_module_param": is_module_param,
                "type_hint": type_hint,
            }
        )
    return params


def _extract_forward_args(forward_func: ast.FunctionDef | None) -> list[str]:
    if not forward_func:
        return []
    return [a.arg for a in forward_func.args.args if a.arg != "self"]


def _extract_config_sections(source: str, from_dict_func: ast.FunctionDef | None) -> list[str]:
    if not from_dict_func:
        return []
    seg = ast.get_source_segment(source, from_dict_func) or ""
    sections = sorted(set(re.findall(r'dicts\["([^"]+)"\]', seg)))
    return [s for s in sections if s not in {"Settings", "Info"}]


def _scan_module(
    repo_root: Path,
    rel_path: str,
    kind: str,
    excluded: set[str],
) -> list[dict[str, Any]]:
    full_path = repo_root / rel_path
    source = full_path.read_text(encoding="utf-8")
    tree = ast.parse(source)
    items: list[dict[str, Any]] = []
    for node in tree.body:
        if not isinstance(node, ast.ClassDef):
            continue
        if node.name in excluded:
            continue

        init_func: ast.FunctionDef | None = None
        forward_func: ast.FunctionDef | None = None
        from_dict_func: ast.FunctionDef | None = None
        for body_node in node.body:
            if isinstance(body_node, ast.FunctionDef) and body_node.name == "__init__":
                init_func = body_node
            elif isinstance(body_node, ast.FunctionDef) and body_node.name == "forward":
                forward_func = body_node
            elif isinstance(body_node, ast.FunctionDef) and body_node.name == "from_dict":
                from_dict_func = body_node
        if not init_func:
            continue

        params = _extract_params(source, init_func)
        forward_args = _extract_forward_args(forward_func)
        config_sections = _extract_config_sections(source, from_dict_func)
        unknown_forward_args = [x for x in forward_args if x not in FORWARD_ARG_MAP]
        entry = {
                "kind": kind,
                "name": node.name,
                "params": params,
                "forward_args": forward_args,
                "from_dict_sections": config_sections,
                "requires_switch": any(p["name"] == "switch_func" for p in params),
                "supports_pipeline": bool(forward_args),
                "unknown_forward_args": unknown_forward_args,
            }
        if kind == "cv":
            entry["output_size"] = CV_OUTPUT_SIZES.get(node.name)
        items.append(entry)
    items.sort(key=lambda x: x["name"])
    return items


def _science_dir(repo_root: Path) -> Path:
    for base_dir in (repo_root / "pygas" / "base", repo_root / "base"):
        if base_dir.is_dir():
            return base_dir
    raise ValueError(f"Invalid repo_dir (missing pyGAS scientific sources): {repo_root}")


def build_catalog(repo_root: Path = INSTALL_ROOT) -> dict[str, Any]:
    base_dir = _science_dir(repo_root)
    cv = _scan_module(base_dir, "colvar.py", "cv", EXCLUDED_CV)
    bias = _scan_module(base_dir, "bias.py", "bias", EXCLUDED_BIAS)
    switch = _scan_module(base_dir, "switch.py", "switch", EXCLUDED_SWITCH)
    neighbor = _scan_module(base_dir, "neighbor.py", "neighbor", EXCLUDED_NEIGHBOR)

    cv = [
        x
        for x in cv
        if x["supports_pipeline"]
        and all(arg in FORWARD_ARG_MAP for arg in x["forward_args"])
    ]
    bias = [
        x
        for x in bias
        if x["forward_args"] in (["cv", "cv_traj"], ["cv", "cv_traj", "bias_traj"])
    ]
    switch = [x for x in switch if x["supports_pipeline"]]
    neighbor = [
        x
        for x in neighbor
        if x["supports_pipeline"]
        and x["forward_args"] == ["pos", "cell", "side_array"]
    ]
    return {"cv": cv, "bias": bias, "switch": switch, "neighbor": neighbor}
