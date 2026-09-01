#!/usr/bin/env python3
"""Benchmark serialized pyGAS MetaD models on CUDA with real structure/history."""

from __future__ import annotations

import argparse
import json
import statistics
import time
from pathlib import Path

import numpy as np
import torch
from ase.io import read
from ase.neighborlist import neighbor_list


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", action="append", required=True, metavar="LABEL=PATH")
    parser.add_argument("--structure", type=Path, required=True)
    parser.add_argument("--gaussian", type=Path, required=True)
    parser.add_argument("--prefixes", type=int, nargs="+", default=(1_000, 10_000, 100_000))
    parser.add_argument("--cutoff", type=float, default=4.0, help="Atomic neighbor cutoff in Angstrom")
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--iterations", type=int, default=50)
    parser.add_argument("--batches", type=int, default=5)
    parser.add_argument("--output", type=Path)
    return parser.parse_args()


def parse_models(items: list[str]) -> list[tuple[str, Path]]:
    result = []
    for item in items:
        if "=" not in item:
            raise ValueError(f"Expected LABEL=PATH, got {item!r}")
        label, raw_path = item.split("=", 1)
        result.append((label, Path(raw_path)))
    return result


def make_structure_inputs(path: Path, cutoff: float, device: torch.device) -> dict[str, torch.Tensor]:
    atoms = read(path)
    source, target = neighbor_list("ij", atoms, cutoff)
    side_array = np.column_stack((source, target)).astype(np.int64, copy=False)
    return {
        "positions": torch.as_tensor(atoms.positions, dtype=torch.float64, device=device),
        "cell": torch.as_tensor(atoms.cell.array, dtype=torch.float64, device=device),
        "side_array": torch.as_tensor(side_array, dtype=torch.int64, device=device),
    }


def snapshot(output: dict[str, torch.Tensor]) -> dict[str, object]:
    return {
        "cv": output["cv_now"].detach().cpu().tolist(),
        "bias_eV": float(output["bias"].detach().cpu()),
        "forces": output["forces"].detach().cpu(),
        "virial": output["virial"].detach().cpu(),
    }


def main() -> None:
    args = parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required")
    if args.warmup < 0 or args.iterations < 1 or args.batches < 1:
        raise ValueError("warmup must be non-negative; iterations/batches must be positive")
    models = parse_models(args.model)
    device = torch.device("cuda")
    structure = make_structure_inputs(args.structure, args.cutoff, device)
    gaussian = np.loadtxt(args.gaussian, max_rows=max(args.prefixes))
    if gaussian.ndim != 2 or gaussian.shape[1] != 3:
        raise ValueError("Expected GASGaussian columns: bias cv0 cv1")

    records: list[dict[str, object]] = []
    snapshots: dict[tuple[str, int], dict[str, object]] = {}
    for prefix in args.prefixes:
        if prefix > len(gaussian):
            raise ValueError(f"Requested {prefix:,} hills but only loaded {len(gaussian):,}")
        cv_traj = torch.as_tensor(gaussian[:prefix, 1:], dtype=torch.float64, device=device)
        bias_traj = torch.as_tensor(gaussian[:prefix, 0], dtype=torch.float64, device=device)
        for label, model_path in models:
            model = torch.jit.load(str(model_path), map_location=device).eval()
            inputs = dict(structure)
            inputs.update(
                cv_traj=cv_traj,
                bias_traj=bias_traj,
                saved_cv_nums=torch.tensor(prefix, dtype=torch.int32, device=device),
            )
            for _ in range(args.warmup):
                output = model(inputs)
            torch.cuda.synchronize()
            batch_times_ms = []
            for _ in range(args.batches):
                start = time.perf_counter()
                for _ in range(args.iterations):
                    output = model(inputs)
                torch.cuda.synchronize()
                batch_times_ms.append(
                    (time.perf_counter() - start) * 1000.0 / args.iterations
                )
            info: dict[str, object] = {
                "label": label,
                "model": str(model_path),
                "hills": prefix,
                "latency_median_ms": statistics.median(batch_times_ms),
                "latency_min_ms": min(batch_times_ms),
                "latency_max_ms": max(batch_times_ms),
                "batch_times_ms": batch_times_ms,
            }
            if hasattr(model.metad, "rebuild_count"):
                info["neighbor_rebuilds"] = int(model.metad.rebuild_count)
                info["neighbor_candidates"] = int(model.metad.cached_indices.numel())
            records.append(info)
            snapshots[(label, prefix)] = snapshot(output)

    reference_label = models[0][0]
    comparisons = []
    for prefix in args.prefixes:
        reference = snapshots[(reference_label, prefix)]
        reference_force = reference["forces"]
        reference_virial = reference["virial"]
        assert isinstance(reference_force, torch.Tensor)
        assert isinstance(reference_virial, torch.Tensor)
        for label, _ in models[1:]:
            value = snapshots[(label, prefix)]
            force = value["forces"]
            virial = value["virial"]
            assert isinstance(force, torch.Tensor)
            assert isinstance(virial, torch.Tensor)
            force_delta = force - reference_force
            virial_delta = virial - reference_virial
            comparisons.append(
                {
                    "reference": reference_label,
                    "label": label,
                    "hills": prefix,
                    "bias_abs_error_eV": abs(float(value["bias_eV"]) - float(reference["bias_eV"])),
                    "force_rmse_eV_per_A": float(torch.sqrt(torch.mean(force_delta**2))),
                    "force_max_abs_eV_per_A": float(torch.max(torch.abs(force_delta))),
                    "virial_rmse_eV": float(torch.sqrt(torch.mean(virial_delta**2))),
                    "cv_max_abs_error": max(
                        abs(float(a) - float(b))
                        for a, b in zip(value["cv"], reference["cv"])
                    ),
                }
            )

    payload = {
        "device": torch.cuda.get_device_name(0),
        "torch": torch.__version__,
        "n_edges": int(structure["side_array"].shape[0]),
        "warmup": args.warmup,
        "iterations": args.iterations,
        "batches": args.batches,
        "records": records,
        "comparisons": comparisons,
    }
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
