#!/usr/bin/env python3
"""Run prepared GPU-Sampling MetaD cases and summarize wall-clock timing."""

from __future__ import annotations

import argparse
import json
import re
import shutil
import statistics
import subprocess
import time
from pathlib import Path


RUN_TIME_RE = re.compile(r"Time used for this run = ([0-9.eE+-]+) second")
SPEED_RE = re.compile(r"Speed of this run = ([0-9.eE+-]+) atom\*step/second")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--executable", type=Path, required=True)
    parser.add_argument("--input-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--label", default="baseline")
    return parser.parse_args()


def parse_metric(pattern: re.Pattern[str], text: str, label: str) -> float:
    matches = pattern.findall(text)
    if not matches:
        raise RuntimeError(f"GPU-Sampling output is missing {label}")
    return float(matches[-1])


def main() -> None:
    args = parse_args()
    if args.repeats < 1:
        raise ValueError("--repeats must be positive")
    cases = sorted(
        (path for path in args.input_root.glob("hills-*") if path.is_dir()),
        key=lambda path: int(path.name.split("-", 1)[1]),
    )
    if not cases:
        raise ValueError(f"No hills-* cases found under {args.input_root}")

    args.output.mkdir(parents=True, exist_ok=True)
    records: list[dict[str, object]] = []
    for case in cases:
        hills = int(case.name.split("-", 1)[1])
        for repeat in range(1, args.repeats + 1):
            run_dir = args.output / args.label / case.name / f"repeat-{repeat}"
            if run_dir.exists():
                shutil.rmtree(run_dir)
            shutil.copytree(case, run_dir)
            start = time.perf_counter()
            completed = subprocess.run(
                [str(args.executable)],
                cwd=run_dir,
                text=True,
                capture_output=True,
                check=False,
            )
            process_wall = time.perf_counter() - start
            (run_dir / "stdout.txt").write_text(completed.stdout, encoding="utf-8")
            (run_dir / "stderr.txt").write_text(completed.stderr, encoding="utf-8")
            if completed.returncode != 0 or "Finished running GPU-Sampling." not in completed.stdout:
                raise RuntimeError(
                    f"{case.name} repeat {repeat} failed with code {completed.returncode}; "
                    f"see {run_dir}"
                )
            records.append(
                {
                    "variant": args.label,
                    "hills": hills,
                    "repeat": repeat,
                    "run_time_s": parse_metric(RUN_TIME_RE, completed.stdout, "run time"),
                    "atom_steps_per_s": parse_metric(SPEED_RE, completed.stdout, "speed"),
                    "process_wall_s": process_wall,
                    "run_dir": str(run_dir),
                }
            )

    summary = []
    for hills in sorted({int(record["hills"]) for record in records}):
        selected = [record for record in records if record["hills"] == hills]
        run_times = [float(record["run_time_s"]) for record in selected]
        speeds = [float(record["atom_steps_per_s"]) for record in selected]
        summary.append(
            {
                "variant": args.label,
                "hills": hills,
                "repeats": len(selected),
                "run_time_median_s": statistics.median(run_times),
                "run_time_min_s": min(run_times),
                "run_time_max_s": max(run_times),
                "speed_median_atom_steps_per_s": statistics.median(speeds),
            }
        )

    payload = {"records": records, "summary": summary}
    result_path = args.output / f"{args.label}.json"
    result_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
