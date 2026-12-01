#!/usr/bin/env python3
"""Minimal environment/runnability check for the Studio ``pygas.build`` route.

The test renders nothing itself: it runs the repository's real user-facing
entry point, ``python -m pygas compile`` (implementation
``pygas/tools/compile_workflow.py``), on a small saved CV workflow that ships in this
case directory.  It then verifies the three declared products in the current
working directory (the task output directory).

Scope: installation, imports, entry point and product contract only.  This is
not a code-correctness regression, not a GPU/AOTI check and not a scientific
validation.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path


def case_directory() -> Path:
    return Path(__file__).resolve().parent


def repository_root() -> Path:
    """Locate the pyGAS repository in a source checkout or a delivered package."""
    case = case_directory()
    for parent in case.parents:
        if (parent / "pyproject.toml").is_file() and (parent / "pygas" / "base" / "colvar.py").is_file():
            return parent
    # Delivered package layout: <package>/pygas-tests/<case>/ next to <package>/pygas/.
    for parent in case.parents:
        candidate = parent / "pygas"
        if (candidate / "pyproject.toml").is_file() and (candidate / "pygas" / "base" / "colvar.py").is_file():
            return candidate
    try:
        from pygas.resources import INSTALL_ROOT
    except ModuleNotFoundError as exc:
        raise SystemExit("build.basic: install pyGAS or use a source checkout") from exc
    return INSTALL_ROOT


def subprocess_environment(repository: Path) -> dict[str, str]:
    environment = dict(os.environ)
    paths = [str(repository)]
    if environment.get("PYTHONPATH"):
        paths.append(environment["PYTHONPATH"])
    environment["PYTHONPATH"] = os.pathsep.join(paths)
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
        raise SystemExit("build.basic: command failed with exit code " + str(completed.returncode))
    return completed


def require_product(path: Path) -> None:
    if not path.is_file() or path.stat().st_size == 0:
        raise SystemExit("build.basic: missing or empty product " + str(path))


def main() -> int:
    repository = repository_root()
    case = case_directory()
    output = Path.cwd()
    environment = subprocess_environment(repository)

    run(
        [
            sys.executable, "-m", "pygas", "compile",
            case / "workflow.yaml",
            "-m", case / "model.xyz",
            "-c", case / "GAScfg.yaml",
            "--pt", output / "GASCVModel.pt",
            "--device", "cpu",
        ],
        cwd=output,
        environment=environment,
    )

    for name in ("GASCVModel.pt", "GASCVModel.manifest.json", "GASCVModel.compile.json"):
        require_product(output / name)

    report = json.loads((output / "GASCVModel.compile.json").read_text(encoding="utf-8"))
    manifest = json.loads((output / "GASCVModel.manifest.json").read_text(encoding="utf-8"))
    if report.get("ok") is not True or report.get("route") != "bias":
        raise SystemExit("build.basic: compile report does not declare ok=true route=bias")
    selfcheck = (report.get("selfchecks") or {}).get("torchscript") or {}
    if selfcheck.get("saved_reload_selfcheck") != "passed":
        raise SystemExit("build.basic: compile report has no saved-reload torchscript selfcheck")
    artifact = ((manifest.get("artifacts") or {}).get("torchscript") or {})
    if manifest.get("route") != "bias" or Path(str(artifact.get("path", ""))).name != "GASCVModel.pt":
        raise SystemExit("build.basic: manifest does not declare the bias TorchScript artifact")

    print("build.basic passed: GASCVModel.pt + manifest + compile report emitted in " + str(output))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
