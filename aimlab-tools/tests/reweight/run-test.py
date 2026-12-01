#!/usr/bin/env python3
"""Minimal environment/runnability check for the Studio ``pygas.reweight`` route.

The route's real implementation is ``pygas reweight`` from ``pygas/entrypoints/cli.py``
(``pygas.base.analysis.run_wtmetad_reweight_from_files``).  No serialized WTMetaD
artifact is tracked in Git, so this minimal case builds the small TorchScript
model with the repository's real tracked asset
``agents/skills/pygas-build-bias-model/assets/build_wtmetad_cn.py`` in a
temporary directory, then runs the real CLI with the case resources
(``GASGaussian.txt``/``fes.yaml`` copied from the repository's own reweight
test) and verifies the declared products in the task output directory.

Scope: installation, imports, entry point and product contract only.  It does
not establish scientific convergence and is not a code-correctness regression.
"""

from __future__ import annotations

import os
import subprocess
import sys
import tempfile
from pathlib import Path

try:
    import numpy as np
except ImportError as error:  # pragma: no cover - environment check
    raise SystemExit("reweight.basic: numpy import failed: " + str(error))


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
        raise SystemExit("reweight.basic: install pyGAS or use a source checkout") from exc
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
        raise SystemExit("reweight.basic: command failed with exit code " + str(completed.returncode))
    return completed


def require_product(path: Path) -> None:
    if not path.is_file() or path.stat().st_size == 0:
        raise SystemExit("reweight.basic: missing or empty product " + str(path))


def main() -> int:
    repository = repository_root()
    case = case_directory()
    output = Path.cwd()
    environment = subprocess_environment(repository)
    builder = repository / "agents" / "skills" / "pygas-build-bias-model" / "assets" / "build_wtmetad_cn.py"
    if not builder.is_file():
        raise SystemExit("reweight.basic: missing tracked build template " + str(builder))

    with tempfile.TemporaryDirectory(prefix="pygas-reweight-") as directory:
        workspace = Path(directory)
        model = workspace / "wtmetad.pt"
        run(
            [
                sys.executable, builder, case / "model.xyz", model,
                "--sigma", "0.1", "--weight", "0.01", "--temp", "300", "--gamma", "10",
            ],
            cwd=workspace,
            environment=environment,
        )
        if not model.is_file() or model.stat().st_size == 0:
            raise SystemExit("reweight.basic: WTMetaD TorchScript model was not produced")
        run(
            [
                sys.executable, "-m", "pygas", "reweight", model,
                case / "GASGaussian.txt", case / "fes.yaml",
                "--rbias-out", output / "GASrGaussian.txt",
                "--fes-out", output / "GASFES.txt",
                "--png-out", output / "FES.png",
            ],
            cwd=output,
            environment=environment,
        )

    for name in ("GASrGaussian.txt", "GASFES.txt", "FES.png"):
        require_product(output / name)

    fes_lines = (output / "GASFES.txt").read_text(encoding="utf-8").splitlines()
    if not fes_lines or not fes_lines[0].startswith("#! FIELDS"):
        raise SystemExit("reweight.basic: GASFES.txt has no '#! FIELDS' header")
    fes = np.loadtxt(output / "GASFES.txt", ndmin=2)
    if fes.shape != (10, 4):
        raise SystemExit("reweight.basic: GASFES.txt expected 10 rows x 4 columns, got " + str(fes.shape))

    rbias_lines = (output / "GASrGaussian.txt").read_text(encoding="utf-8").splitlines()
    if not rbias_lines or not rbias_lines[0].startswith("#! FIELDS"):
        raise SystemExit("reweight.basic: GASrGaussian.txt has no '#! FIELDS' header")
    rbias = np.loadtxt(output / "GASrGaussian.txt", ndmin=2)
    if rbias.shape != (3, 5):
        raise SystemExit("reweight.basic: GASrGaussian.txt expected 3 hills x 5 columns, got " + str(rbias.shape))

    with (output / "FES.png").open("rb") as handle:
        if handle.read(8) != b"\x89PNG\r\n\x1a\n":
            raise SystemExit("reweight.basic: FES.png is not a PNG file")

    print("reweight.basic passed: GASrGaussian.txt, GASFES.txt and FES.png emitted in " + str(output))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
