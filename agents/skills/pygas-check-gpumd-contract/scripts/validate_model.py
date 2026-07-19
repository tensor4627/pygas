#!/usr/bin/env python3
"""Validate a saved pyGAS TorchScript model against known Python/C++ ABIs."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch
from ase.io import read
from ase.neighborlist import neighbor_list


def infer_cv_size(model: torch.jit.ScriptModule) -> int | None:
    if hasattr(model, "cv_dim"):
        try:
            return int(getattr(model, "cv_dim"))
        except (TypeError, ValueError):
            pass
    matches: list[int] = []
    for _, module in model.named_modules():
        if hasattr(module, "sigma"):
            sigma = getattr(module, "sigma")
            if isinstance(sigma, torch.Tensor):
                matches.append(int(sigma.numel()))
    return matches[0] if matches and len(set(matches)) == 1 else None


def build_side_array(atoms, cutoff: float, device: torch.device) -> torch.Tensor:
    i, j = neighbor_list("ij", atoms, cutoff, self_interaction=False)
    edges = np.column_stack((i, j)).astype(np.int64, copy=False)
    return torch.as_tensor(edges, device=device, dtype=torch.int64).reshape(-1, 2)


def load_history(
    path: str | None,
    cv_size: int,
    history_size: int,
    device: torch.device,
    dtype: torch.dtype,
) -> tuple[torch.Tensor, torch.Tensor, int]:
    if path:
        data = np.loadtxt(path, ndmin=2)
        if data.shape[1] < cv_size + 1:
            raise ValueError(f"history needs at least {cv_size + 1} columns, got {data.shape[1]}")
        bias = data[:, 0]
        cv = data[:, 1 : cv_size + 1]
        return (
            torch.as_tensor(cv, device=device, dtype=dtype),
            torch.as_tensor(bias, device=device, dtype=dtype),
            int(data.shape[0]),
        )
    cv = torch.zeros((history_size, cv_size), device=device, dtype=dtype)
    bias = torch.zeros((history_size,), device=device, dtype=dtype)
    return cv, bias, history_size


def tensor_summary(value: torch.Tensor) -> dict[str, Any]:
    detached = value.detach()
    summary: dict[str, Any] = {
        "shape": list(detached.shape),
        "dtype": str(detached.dtype),
        "device": str(detached.device),
        "numel": int(detached.numel()),
    }
    if detached.numel() and (detached.is_floating_point() or detached.is_complex()):
        summary["finite"] = bool(torch.isfinite(detached).all().item())
    return summary


def require_finite(outputs: dict[str, torch.Tensor]) -> None:
    for key, value in outputs.items():
        if value.is_floating_point() and value.numel() and not bool(torch.isfinite(value).all().item()):
            raise ValueError(f"output {key!r} contains NaN or Inf")


def classify(outputs: dict[str, torch.Tensor], requested: str) -> str:
    if requested != "auto":
        return requested
    if "status" in outputs and "commitor" in outputs:
        return "monitor"
    if {"cv_now", "bias", "forces", "virial"}.issubset(outputs):
        # Bias and CV-only models deliberately share the GASMD dictionary ABI.
        # Inferring CV-only from an initially zero MetaD bias would be unsafe.
        return "bias"
    raise ValueError(f"cannot classify output keys: {sorted(outputs)}")


def validate(mode: str, outputs: dict[str, torch.Tensor], n_atoms: int, cv_size: int) -> list[str]:
    warnings: list[str] = []
    if mode == "monitor":
        required = {"status", "commitor"}
        missing = required.difference(outputs)
        if missing:
            raise ValueError(f"monitor output missing keys: {sorted(missing)}")
        if outputs["status"].numel() != 1:
            raise ValueError("monitor status must contain exactly one value")
        commitor = outputs["commitor"]
        if commitor.ndim != 1 or commitor.numel() != cv_size:
            raise ValueError(f"commitor must have shape ({cv_size},), got {tuple(commitor.shape)}")
        if commitor.dtype != torch.float64:
            warnings.append("GPUMD monitor logging expects a float64 commitor tensor")
        warnings.append("deployed Path/FFS target-stage routing must be verified in a real C++ smoke test")
    else:
        required = {"cv_now", "bias", "forces", "virial"}
        missing = required.difference(outputs)
        if missing:
            raise ValueError(f"{mode} output missing keys: {sorted(missing)}")
        if outputs["cv_now"].numel() != cv_size:
            raise ValueError(f"cv_now has {outputs['cv_now'].numel()} values; expected {cv_size}")
        if outputs["bias"].numel() != 1:
            raise ValueError("bias must contain exactly one value")
        if tuple(outputs["forces"].shape) != (n_atoms, 3):
            raise ValueError(f"forces must have shape ({n_atoms}, 3)")
        if outputs["virial"].ndim != 1 or outputs["virial"].numel() != 9:
            raise ValueError("GPUMD bias/CV-only virial must be a flat nine-value tensor")
        if mode == "cvonly":
            if bool(torch.count_nonzero(outputs["bias"]).item()):
                raise ValueError("CV-only bias must be zero")
            warnings.append("CV-only uses the GASMD zero-bias route; it is not a Path/FFS monitor")
    require_finite(outputs)
    return warnings


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model")
    parser.add_argument("structure")
    parser.add_argument("--mode", choices=("auto", "bias", "monitor", "cvonly"), default="auto")
    parser.add_argument("--cutoff", type=float, required=True)
    parser.add_argument("--cv-size", type=int)
    parser.add_argument("--history")
    parser.add_argument("--history-size", type=int, default=0)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()

    if args.cutoff <= 0 or args.history_size < 0:
        raise ValueError("cutoff must be positive and history-size nonnegative")
    device = torch.device(args.device)
    dtype = torch.float64
    model = torch.jit.load(args.model, map_location=device).to(device).eval()
    cv_size = args.cv_size or infer_cv_size(model)
    if not cv_size or cv_size < 1:
        raise ValueError("cannot infer cv-size; pass --cv-size")

    atoms = read(args.structure)
    cell = np.asarray(atoms.cell.array, dtype=float)
    if abs(float(np.linalg.det(cell))) < 1.0e-12:
        raise ValueError("structure cell is singular; provide the simulation cell used by the model")
    side_array = build_side_array(atoms, args.cutoff, device)
    cv_traj, bias_traj, saved = load_history(
        args.history, cv_size, args.history_size, device, dtype
    )
    inputs = {
        "positions": torch.as_tensor(atoms.positions, device=device, dtype=dtype),
        "cell": torch.as_tensor(cell, device=device, dtype=dtype),
        "side_array": side_array,
        "cv_traj": cv_traj,
        "bias_traj": bias_traj,
        "saved_cv_nums": torch.tensor(saved, device=device, dtype=torch.int32),
    }
    raw = model(inputs)
    outputs = {str(key): value for key, value in raw.items()}
    mode = classify(outputs, args.mode)
    warnings = validate(mode, outputs, len(atoms), cv_size)
    if args.mode == "auto" and mode == "bias":
        warnings.append("bias and CV-only share the GASMD ABI; rerun with --mode cvonly to enforce zero-bias semantics")
    if not bool(np.all(atoms.pbc)):
        warnings.append("PCVectorLB wraps all three axes; partial/nonperiodic parity needs an explicit test")
    result = {
        "ok": True,
        "mode": mode,
        "model": str(Path(args.model).resolve()),
        "structure": str(Path(args.structure).resolve()),
        "n_atoms": len(atoms),
        "cv_size": cv_size,
        "cutoff": args.cutoff,
        "n_edges": int(side_array.shape[0]),
        "outputs": {key: tensor_summary(value) for key, value in outputs.items()},
        "warnings": warnings,
    }
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
