#!/usr/bin/env python3
"""Write a complete GPU-Sampling GAScfg.yaml and report the run.in line."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from ase.io import read


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("structure")
    parser.add_argument("output")
    parser.add_argument("--mode", choices=("bias", "cvonly", "path", "ffs"), required=True)
    parser.add_argument("--model", default="GASCVModel.pt")
    parser.add_argument("--gaussian")
    parser.add_argument("--cv-size", type=int, required=True)
    parser.add_argument("--neighbor-rc", type=float, required=True)
    parser.add_argument("--max-neighbors", type=int, required=True)
    parser.add_argument("--max-cv-nums", type=int, default=10000)
    parser.add_argument("--cv-storage-interval", type=int, default=500)
    parser.add_argument("--cv-change-interval", type=int, default=1)
    parser.add_argument("--cv-log-interval", type=int, default=10)
    parser.add_argument("--debug-interval", type=int, default=0)
    parser.add_argument("--target-stage", type=int, default=1)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    positive = {
        "cv-size": args.cv_size,
        "neighbor-rc": args.neighbor_rc,
        "max-neighbors": args.max_neighbors,
        "max-cv-nums": args.max_cv_nums,
        "cv-storage-interval": args.cv_storage_interval,
        "cv-change-interval": args.cv_change_interval,
        "cv-log-interval": args.cv_log_interval,
    }
    bad = [name for name, value in positive.items() if value <= 0]
    if bad:
        raise ValueError("values must be positive: " + ", ".join(bad))
    if args.debug_interval < 0:
        raise ValueError("debug-interval must be nonnegative")
    output = Path(args.output)
    if output.exists() and not args.overwrite:
        raise FileExistsError(f"refusing to overwrite {output}; pass --overwrite")

    n_atoms = len(read(args.structure))
    lines = [
        "# Generated for the deployed GPUMD GPU-Sampling interface",
        f"max_cv_nums: {args.max_cv_nums}",
        f"cv_size: {args.cv_size}",
        f"cv_storage_interval: {args.cv_storage_interval}",
        f"cv_change_interval: {args.cv_change_interval}",
        f"cv_log_interval: {args.cv_log_interval}",
        f"neighbor_rc: {args.neighbor_rc}",
        f"max_neighbors: {args.max_neighbors}",
        f"n_atoms: {n_atoms}",
        f"debug_interval: {args.debug_interval}",
    ]
    warnings: list[str] = []
    if args.mode in {"path", "ffs"}:
        lines.append(f"target_stage: {args.target_stage}")
        warnings.append("current PSConfig reads target_stage only when MetaCell is present")
        warnings.append("verify Path/FFS stopping semantics in the exact C++ build")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text("\n".join(lines) + "\n", encoding="utf-8")

    if args.mode in {"bias", "cvonly"}:
        parts = ["GASMD", args.model, output.name]
        if args.gaussian:
            parts.append(args.gaussian)
    elif args.mode == "path":
        parts = ["PathSampling", args.model, output.name]
    else:
        parts = ["FFSampling", args.model, output.name]
    print(json.dumps({"config": str(output.resolve()), "run_in": " ".join(parts), "warnings": warnings}, indent=2))


if __name__ == "__main__":
    main()
