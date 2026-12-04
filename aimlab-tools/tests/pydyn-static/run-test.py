"""Build a pyGAS TorchScript artifact and exercise PyDyn native force composition."""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
import time


class Blocked(RuntimeError):
    pass


CASE_CAPACITIES = {"max_neighbors": 32, "history_capacity": 16}


def builder_command(python: str, builder: Path, structure: Path, artifact: Path) -> list[str]:
    return [str(python), str(builder), str(structure), str(artifact),
            "--center", "0.5", "--force-constant", "0.1", "--formats", "torchscript",
            "--cutoff", "3.0", "--max-neighbors", str(CASE_CAPACITIES["max_neighbors"]),
            "--history-capacity", str(CASE_CAPACITIES["history_capacity"])]


def consumer_command(python: Path, structure: Path, artifact: Path, artifact_hash: str,
                     consumer_repo: Path, workdir: Path) -> list[str]:
    return [str(python), str(Path(__file__).resolve()), "consume", str(consumer_repo),
            str(structure), str(artifact), artifact_hash, str(workdir)]


def sha256(file: Path) -> str:
    return hashlib.sha256(file.read_bytes()).hexdigest()


def inside(file: Path, root: Path) -> bool:
    try:
        file.relative_to(root)
        return True
    except ValueError:
        return False


def git(repo: Path, *arguments: str) -> str:
    result = subprocess.run(
        ["git", "-c", "safe.directory=" + str(repo), "-C", str(repo), *arguments],
        text=True, capture_output=True, timeout=15,
    )
    if result.returncode:
        raise Blocked("Cannot inspect selected Git source: " + result.stderr.strip())
    return result.stdout.strip()


def run_stage(command: list[str], cwd: Path, sources: tuple[Path, ...], name: str,
              timeout: int, receipt: dict) -> None:
    environment = dict(os.environ)
    environment["PYTHONPATH"] = os.pathsep.join(str(source) for source in sources)
    environment["PYTHONDONTWRITEBYTECODE"] = "1"
    stage = {"command": command, "cwd": str(cwd), "status": "running"}
    receipt["stages"][name] = stage
    stdout_path, stderr_path = cwd / (name + ".stdout.log"), cwd / (name + ".stderr.log")
    with stdout_path.open("w", encoding="utf-8") as stdout, stderr_path.open("w", encoding="utf-8") as stderr:
        process = subprocess.Popen(command, cwd=cwd, env=environment, stdout=stdout,
                                   stderr=stderr, start_new_session=True)
        try:
            code = process.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            # The child is the owned session leader; terminate its whole stage before returning.
            try:
                os.killpg(process.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
            # Keep the leader unreaped until KILL: its PID cannot be reused as another group.
            time.sleep(0.2)
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            process.wait()
            stage.update(status="failed", reason="timeout", exit_code=process.returncode)
            raise RuntimeError(name + " exceeded its bounded runtime")
    stage.update(exit_code=code, stdout=str(stdout_path), stderr=str(stderr_path))
    if code == 2:
        stage["status"] = "blocked"
        raise Blocked(name + " reported missing prerequisites; inspect captured logs")
    if code:
        stage["status"] = "failed"
        raise RuntimeError(name + " exited " + str(code) + "; inspect captured logs")
    stage["status"] = "passed"


def consume(arguments) -> int:
    parser = argparse.ArgumentParser(description="Run the two-step PyDyn artifact check")
    for name in ("pydyn_repo", "structure", "artifact"):
        parser.add_argument(name, type=Path)
    parser.add_argument("artifact_hash")
    parser.add_argument("workdir", type=Path)
    args = parser.parse_args(arguments)
    args.workdir.mkdir(parents=True, exist_ok=False)
    receipt = {"status": "not_run"}
    try:
        try:
            import cupy as cp
            import pydyn
            import torch
            from ase.io import read
            from pydyn.context import SimulationContext
            from pydyn.dynamics import Simulation
            from pydyn.dynamics.ensembles.verlet import VelocityVerlet
            from pydyn.forces import EMTForceModel, ForceEvaluator, LinearCombinationForceModel
            from pydyn.forces.properties import FORCES, POTENTIAL_ENERGY, VIRIAL
            from pydyn.neighbors.cuda_neighbor import CudaNeighborList
            from pydyn.state import State
            from pygas.pydyn import PyGASForceModel, save_checkpoint
            from pygas.runtime import SamplingConfig
        except ImportError as error:
            raise Blocked(f"Missing PyDyn CUDA runtime or force composition capability: {error}") from error
        if not torch.cuda.is_available() or not cp.is_available():
            raise Blocked("PyDyn joint check requires a CUDA device for Torch and CuPy")
        if not inside(Path(pydyn.__file__).resolve(), args.pydyn_repo.resolve()):
            raise RuntimeError("Imported PyDyn is outside the selected checkout")
        if sha256(args.artifact) != args.artifact_hash:
            raise RuntimeError("TorchScript artifact hash changed before consumption")
        atoms = read(args.structure)
        state = State()
        state.from_atoms(atoms)
        config = SamplingConfig("static", tuple(map(int, atoms.numbers)), 1, 3.0, **CASE_CAPACITIES)
        neighbors = CudaNeighborList(len(atoms), config.max_neighbors, config.neighbor_rc)
        bias = PyGASForceModel(args.artifact, config, neighbors, backend="torchscript",
                              log_dir=args.workdir / "sampling")
        physical = EMTForceModel()
        combined = LinearCombinationForceModel({"physical": physical, "bias": bias})
        evaluator = ForceEvaluator.from_model(combined)
        sim = Simulation(state, SimulationContext(), 0.0001, [], VelocityVerlet(evaluator), hooks=[bias])
        sim.run(2)
        properties = [POTENTIAL_ENERGY, FORCES, VIRIAL]
        values = evaluator.compute(state, sim.conditions, properties)
        for name, value in values.items():
            cp.testing.assert_array_equal(value, physical.results[name] + bias.results[name])
        if (sim.step_count != 2 or bias.runtime.last_step != 2 or bias.runtime.revision != 3
                or bias.runtime.model_calls != 3 or not torch.isfinite(bias.runtime.current["cv_now"]).all()):
            raise RuntimeError("Unexpected sampling step, evaluation count or CV")
        checkpoint = save_checkpoint(sim, args.workdir / "checkpoint.pt", physical_id="ASE EMT defaults")
        sim.finalize()
        receipt.update(status="passed", completed_steps=sim.step_count, bias_backend=bias.runtime.backend,
                       sampling_last_step=bias.runtime.last_step, sampling_revision=bias.runtime.revision,
                       bias={"sha256": sha256(args.artifact)}, checkpoint=str(checkpoint),
                       source={"commit": git(args.pydyn_repo, "rev-parse", "HEAD")})
    except Blocked as error:
        receipt.update(status="blocked", reason=str(error))
    except Exception as error:
        receipt.update(status="failed", reason=str(error))
    (args.workdir / "joint-receipt.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(receipt))
    return 0 if receipt["status"] == "passed" else 2 if receipt["status"] == "blocked" else 1


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--consumer-repo", type=Path, required=True)
    parser.add_argument("--consumer-python", type=Path, required=True)
    parser.add_argument("--consumer-commit", required=True)
    parser.add_argument("--environment-id", required=True)
    parser.add_argument("--workdir", type=Path, required=True)
    parser.add_argument("--timeout", type=int, default=90)
    args = parser.parse_args()
    producer = Path(__file__).resolve().parents[3]
    consumer = args.consumer_repo.resolve()
    output = args.workdir.resolve()
    receipt = {"case_id": "build.pydyn-static", "status": "not_run", "stages": {},
               "environment_id": args.environment_id, "selected_backend": "torchscript"}
    created = False
    try:
        if not re.fullmatch(r"[0-9a-f]{40}", args.consumer_commit):
            raise Blocked("--consumer-commit must be the full selected lowercase Git SHA")
        if not args.environment_id.strip() or not 1 <= args.timeout <= 120:
            raise Blocked("Provide an environment identity and timeout in [1,120]")
        if inside(output, producer) or inside(output, consumer) or output.exists():
            raise Blocked("--workdir must be new and outside both source repositories")
        if not (consumer / "pydyn/__init__.py").is_file() or not args.consumer_python.is_absolute() or not args.consumer_python.is_file():
            raise Blocked("Missing versioned PyDyn source or absolute target Python")
        if os.name != "posix":
            raise Blocked("This CUDA joint example must run in Linux/WSL, not native Windows")
        missing = [name for name in ("torch", "ase", "numpy", "yaml") if importlib.util.find_spec(name) is None]
        if missing:
            raise Blocked("Missing producer dependencies: " + ", ".join(missing))
        producer_commit = git(producer, "rev-parse", "HEAD")
        if git(consumer, "rev-parse", "HEAD") != args.consumer_commit:
            raise Blocked("Selected consumer commit does not match its checkout")
        for source in (producer, consumer):
            if git(source, "status", "--porcelain", "--untracked-files=no"):
                raise Blocked("Tracked source changes prevent an exact versioned handoff")
        output.mkdir(parents=True, exist_ok=False)
        created = True
        producer_output, consumer_output = output / "producer", output / "consumer"
        producer_output.mkdir()
        structure = Path(__file__).with_name("model.xyz").resolve()
        artifact = producer_output / "static-bias.pt"
        builder = producer / "agents/skills/pygas-build-bias-model/assets/build_umbrella_cn.py"
        command = builder_command(sys.executable, builder, structure, artifact)
        receipt["case_capacities"] = dict(CASE_CAPACITIES)
        receipt["sources"] = {"pygas": producer_commit, "pydyn": args.consumer_commit}
        receipt["started_at_unix"] = time.time()
        run_stage(command, producer_output, (producer,), "producer", args.timeout, receipt)
        if not artifact.is_file() or not artifact.stat().st_size:
            raise RuntimeError("Producer did not save a real nonempty TorchScript artifact")
        artifact_hash = sha256(artifact)
        receipt["artifact"] = {"path": str(artifact), "sha256": artifact_hash,
                               "structure_sha256": sha256(structure)}
        (producer_output / "source-info.json").write_text(json.dumps({
            "source_commit": producer_commit, "python": sys.executable,
            "python_version": sys.version, "builder_sha256": sha256(builder), "command": command,
        }, indent=2) + "\n", encoding="utf-8")
        target_command = consumer_command(args.consumer_python, structure, artifact,
                                          artifact_hash, consumer, consumer_output)
        run_stage(target_command, output, (consumer, producer), "consumer", args.timeout, receipt)
        target_receipt = consumer_output / "joint-receipt.json"
        if not target_receipt.is_file():
            raise RuntimeError("Consumer did not write its actual joint receipt")
        observed = json.loads(target_receipt.read_text(encoding="utf-8"))
        receipt["consumer_receipt"] = observed
        receipt["consumer_receipt_sha256"] = sha256(target_receipt)
        if observed.get("status") == "blocked":
            raise Blocked("Consumer receipt reports blocked prerequisites")
        if observed.get("status") != "passed" or observed.get("completed_steps") != 2:
            raise RuntimeError("Consumer did not complete the two-step joint example")
        if observed.get("sampling_last_step") != 2 or observed.get("sampling_revision") != 3:
            raise RuntimeError("Consumer sampling lifecycle does not match completed steps")
        if (observed.get("bias") or {}).get("sha256") != artifact_hash:
            raise RuntimeError("Consumer receipt does not identify the original artifact")
        if (observed.get("source") or {}).get("commit") != args.consumer_commit:
            raise RuntimeError("Consumer receipt identifies a different source commit")
        if observed.get("bias_backend") != "torchscript":
            raise RuntimeError("Consumer used a backend other than the selected TorchScript")
        if sha256(artifact) != artifact_hash or git(consumer, "rev-parse", "HEAD") != args.consumer_commit:
            raise RuntimeError("Artifact or selected consumer source changed during the test")
        if git(producer, "rev-parse", "HEAD") != producer_commit:
            raise RuntimeError("Producer source changed during the test")
        for source in (producer, consumer):
            if git(source, "status", "--porcelain", "--untracked-files=no"):
                raise RuntimeError("Tracked source changed during the test without a matching commit")
        receipt["status"] = "passed"
        receipt["scope"] = "upstream_static_artifact_to_actual_pydyn_md_two_steps"
    except Blocked as error:
        receipt.update(status="blocked", reason=str(error))
    except Exception as error:
        receipt.update(status="failed", reason=str(error))
    if created:
        (output / "joint-handoff-receipt.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(receipt))
    return 0 if receipt["status"] == "passed" else 2 if receipt["status"] == "blocked" else 1


if __name__ == "__main__":
    raise SystemExit(consume(sys.argv[2:]) if sys.argv[1:2] == ["consume"] else main())
