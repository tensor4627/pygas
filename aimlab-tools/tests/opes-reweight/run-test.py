#!/usr/bin/env python3
"""Minimal environment/runnability check for the Studio ``pygas.opes-reweight`` route.

The route's real implementation is ``pygas opes-reweight`` from
``pygas/entrypoints/cli.py`` (``pygas.base.opes_analysis.read_opes_log`` /
``reweight_opes_fes`` / ``save_opes_fes``).  This case feeds the CLI the small
headered OPES log and one-dimensional ``fes.yaml`` that ship in this directory,
then verifies the declared products in the task output directory.

Scope: installation, imports, entry point and product contract only.  It does
not establish FES convergence or a barrier, and is not a code regression.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

try:
    import numpy as np
except ImportError as error:  # pragma: no cover - environment check
    raise SystemExit("opes-reweight.basic: numpy import failed: " + str(error))


def case_directory() -> Path:
    return Path(__file__).resolve().parent


def repository_root() -> Path:
    case = case_directory()
    for parent in case.parents:
        if (parent / "pyproject.toml").is_file() and (parent / "pygas" / "base" / "colvar.py").is_file():
            return parent
    for parent in case.parents:
        candidate = parent / "pygas"
        if (candidate / "pyproject.toml").is_file() and (candidate / "pygas" / "base" / "colvar.py").is_file():
            return candidate
    try:
        from pygas.resources import INSTALL_ROOT
    except ModuleNotFoundError as exc:
        raise SystemExit("opes-reweight.basic: install pyGAS or use a source checkout") from exc
    return INSTALL_ROOT


def subprocess_environment(repository: Path) -> dict[str, str]:
    environment = dict(os.environ)
    paths = [str(repository)]
    if environment.get("PYTHONPATH"):
        paths.append(environment["PYTHONPATH"])
    environment["PYTHONPATH"] = os.pathsep.join(paths)
    environment["MPLBACKEND"] = os.environ.get("MPLBACKEND", "Agg")
    return environment


def run(command: list[object], *, cwd: Path, environment: dict[str, str]) -> subprocess.CompletedProcess[str]:
    printable = " ".join(str(item) for item in command)
    print("+ " + printable, flush=True)
    completed = subprocess.run(
        [str(item) for item in command],
        cwd=str(cwd),
        env=environment,
        text=True,
        capture_output=True,
    )
    if completed.stdout:
        sys.stdout.write(completed.stdout)
    if completed.stderr:
        sys.stderr.write(completed.stderr)
    if completed.returncode:
        raise SystemExit("opes-reweight.basic: command failed with exit code " + str(completed.returncode))
    return completed


def require_product(path: Path) -> None:
    if not path.is_file() or path.stat().st_size == 0:
        raise SystemExit("opes-reweight.basic: missing or empty product " + str(path))


def main() -> int:
    repository = repository_root()
    case = case_directory()
    output = Path.cwd()
    environment = subprocess_environment(repository)

    run(
        [
            sys.executable, "-m", "pygas", "opes-reweight",
            case / "OPES_COLVAR", case / "fes.yaml",
        ],
        cwd=output,
        environment=environment,
    )

    for name in ("OPES_FES.txt", "OPES_FES.npz", "OPES_FES.png", "OPES_FES_summary.json"):
        require_product(output / name)

    summary = json.loads((output / "OPES_FES_summary.json").read_text(encoding="utf-8"))
    if summary.get("samples") != 16 or summary.get("total_bins") != 8:
        raise SystemExit("opes-reweight.basic: summary does not report the declared 16 samples / 8 bins")
    if summary.get("rct_used") is not False:
        raise SystemExit("opes-reweight.basic: summary must declare rct_used=false")
    if float(summary.get("effective_sample_size", 0.0)) <= 0.0 or int(summary.get("finite_bins", 0)) < 1:
        raise SystemExit("opes-reweight.basic: summary has no positive ESS / finite bins")

    with np.load(output / "OPES_FES.npz") as archive:
        declared = {"axes", "probability", "free_energy", "log_weights",
                    "effective_sample_size", "block_rmse"}
        missing = declared.difference(archive.files)
        if missing:
            raise SystemExit("opes-reweight.basic: OPES_FES.npz is missing keys " + ", ".join(sorted(missing)))
        if archive["probability"].shape != (8,):
            raise SystemExit("opes-reweight.basic: OPES_FES.npz probability is not one-dimensional")
        if archive["log_weights"].shape != (16,):
            raise SystemExit("opes-reweight.basic: OPES_FES.npz log_weights does not cover 16 samples")

    fes = np.loadtxt(output / "OPES_FES.txt", ndmin=2)
    if fes.shape != (8, 3):
        raise SystemExit("opes-reweight.basic: OPES_FES.txt expected 8 rows x 3 columns, got " + str(fes.shape))

    with (output / "OPES_FES.png").open("rb") as handle:
        if handle.read(8) != b"\x89PNG\r\n\x1a\n":
            raise SystemExit("opes-reweight.basic: OPES_FES.png is not a PNG file")

    print("opes-reweight.basic passed: OPES_FES.txt/.npz/.png/_summary.json emitted in " + str(output))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
