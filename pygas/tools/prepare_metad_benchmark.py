#!/usr/bin/env python3
"""Prepare reproducible GPU-Sampling restart benchmarks for hill prefixes."""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path


DEFAULT_PREFIXES = (1_000, 10_000, 100_000)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--structure", type=Path, required=True)
    parser.add_argument("--potential", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--prefixes", type=int, nargs="+", default=DEFAULT_PREFIXES)
    parser.add_argument("--steps", type=int, default=200)
    parser.add_argument("--debug-interval", type=int, default=0)
    parser.add_argument("--storage-interval", type=int, default=1_000_000_000)
    return parser.parse_args()


def write_prefix(source: Path, destination: Path, count: int) -> None:
    with source.open("r", encoding="utf-8") as src, destination.open(
        "w", encoding="utf-8", newline="\n"
    ) as dst:
        for index, line in enumerate(src):
            if index == count:
                break
            dst.write(line)
        else:
            raise ValueError(f"{source} contains fewer than {count:,} hills")


def main() -> None:
    args = parse_args()
    if (
        args.steps < 1
        or args.storage_interval < 1
        or any(prefix < 1 for prefix in args.prefixes)
    ):
        raise ValueError("steps, storage interval, and prefixes must be positive")
    args.output.mkdir(parents=True, exist_ok=True)

    for count in args.prefixes:
        run_dir = args.output / f"hills-{count}"
        run_dir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(args.model, run_dir / "GASCVModel.pt")
        shutil.copy2(args.structure, run_dir / "model.xyz")
        shutil.copy2(args.potential, run_dir / "nep.txt")
        write_prefix(args.source, run_dir / "GASGaussian.txt", count)

        (run_dir / "GAScfg.yaml").write_text(
            "\n".join(
                (
                    "max_cv_nums: 200000",
                    "cv_size: 2",
                    f"cv_storage_interval: {args.storage_interval}",
                    "cv_change_interval: 1",
                    "cv_log_interval: 1000000000",
                    "cv_log_path: GASCVlog.txt",
                    "neighbor_rc: 4.0",
                    "max_neighbors: 100",
                    "n_atoms: 2048",
                    f"debug_interval: {args.debug_interval}",
                    "",
                )
            ),
            encoding="utf-8",
        )
        (run_dir / "run.in").write_text(
            "\n".join(
                (
                    "potential nep.txt",
                    "GASMD GASCVModel.pt GAScfg.yaml GASGaussian.txt",
                    "ensemble npt_mttk temp 300 300 tri 50 50",
                    "time_step 1",
                    "dump_thermo 1000000000",
                    f"run {args.steps}",
                    "",
                )
            ),
            encoding="utf-8",
        )


if __name__ == "__main__":
    main()
