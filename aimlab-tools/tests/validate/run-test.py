#!/usr/bin/env python3
"""Minimal environment/runnability check for the Studio ``bias.validate`` route.

The route's real implementation is
``agents/skills/pygas-check-gpumd-contract/scripts/validate_model.py``; the
Studio adapter launches it with ``python <script> <bias> <structure> --mode ...
--cutoff ... --cv-size ... --device cuda``.  This minimal case first builds the
small WTMetaD TorchScript model with the repository's real tracked build asset
``agents/skills/pygas-build-bias-model/assets/build_wtmetad_cn.py`` (no
artifact of that kind is tracked in Git), then runs the validator on it with
``--device cpu`` and saves the parsed JSON report in the task output directory.

Scope: installation, imports, entry point, ABI/product contract only.  It is
not a GPU/AOTI check, not a scientific validation and not a code regression.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path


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
        raise SystemExit("validate.basic: install pyGAS or use a source checkout") from exc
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
        raise SystemExit("validate.basic: command failed with exit code " + str(completed.returncode))
    return completed


def main() -> int:
    repository = repository_root()
    case = case_directory()
    output = Path.cwd()
    environment = subprocess_environment(repository)
    builder = repository / "agents" / "skills" / "pygas-build-bias-model" / "assets" / "build_wtmetad_cn.py"
    validator = repository / "agents" / "skills" / "pygas-check-gpumd-contract" / "scripts" / "validate_model.py"
    for script in (builder, validator):
        if not script.is_file():
            raise SystemExit("validate.basic: missing tracked repository script " + str(script))

    with tempfile.TemporaryDirectory(prefix="pygas-validate-") as directory:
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
            raise SystemExit("validate.basic: WTMetaD TorchScript model was not produced")
        completed = run(
            [
                sys.executable, validator, model, case / "model.xyz",
                "--mode", "bias", "--cutoff", "2.5", "--cv-size", "1",
                "--history-size", "2", "--device", "cpu",
            ],
            cwd=workspace,
            environment=environment,
        )

    try:
        report = json.loads(completed.stdout)
    except json.JSONDecodeError as error:
        raise SystemExit("validate.basic: validator output is not JSON: " + str(error))
    if report.get("ok") is not True or report.get("mode") != "bias":
        raise SystemExit("validate.basic: validator report does not declare ok=true mode=bias")
    if report.get("n_atoms") != 2 or report.get("cv_size") != 1 or float(report.get("cutoff", 0.0)) != 2.5:
        raise SystemExit("validate.basic: validator report does not describe the declared structure/cutoff")
    outputs = report.get("outputs") or {}
    forces = (outputs.get("forces") or {}).get("shape")
    virial = (outputs.get("virial") or {}).get("shape")
    if forces != [2, 3] or virial != [9]:
        raise SystemExit("validate.basic: validator report has unexpected forces/virial shapes")

    (output / "validate-result.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print("validate.basic passed: GASMD ABI report saved to " + str(output / "validate-result.json"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
