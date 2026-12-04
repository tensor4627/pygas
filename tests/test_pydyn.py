"""CUDA regression for PyDyn's native composition and a deposited-hill restart."""
import importlib.util
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

import torch

from pygas.base.bias import WTMetaDGaussianBias
from pygas.base.combine import WTMetaDProcedure
from pygas.runtime import SamplingConfig


class CartesianWTMetaD(WTMetaDProcedure):
    def __init__(self):
        super().__init__()
        self.hills = WTMetaDGaussianBias(
            sigma=torch.tensor([0.25]), weight=torch.tensor([0.1]), scale=torch.ones(1),
            temp=300.0, bias_factor=10.0,
        )

    def _cal_bias(self, pos, cell, side_array, cv_traj, bias_traj):
        cv = (pos[0, 0] + 0.1 * cell[0, 0]).reshape(1)
        return self.hills(cv, cv_traj, bias_traj), cv.detach()


class TestOptionalPyDyn(unittest.TestCase):
    def test_standalone_imports_without_pydyn_or_cupy(self):
        code = """
import sys
sys.modules['cupy'] = None
sys.modules['pydyn'] = None
from pygas import ArtifactRunner, build_model, export_model_bundle
from pygas.runtime import BiasRuntime
assert 'pygas._pydyn_resident' not in sys.modules
try:
    from pygas.pydyn import PyGASForceModel
except ImportError as error:
    assert 'separately installed PyDyn and CuPy' in str(error), str(error)
else:
    raise AssertionError('The optional bridge imported without its dependencies')
"""
        process = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
        self.assertEqual(process.returncode, 0, process.stderr)


@unittest.skipUnless(torch.cuda.is_available() and importlib.util.find_spec("cupy")
                     and importlib.util.find_spec("pydyn"), "requires PyDyn and CuPy on real CUDA")
class TestPyDynComposition(unittest.TestCase):
    def create_sim(self, artifact, *, backend=None, ensemble="nve", bias_weight=0.75, log_dir=None):
        import cupy as cp
        from ase import Atoms
        from pydyn.constraints import RemoveCOMMomentum
        from pydyn.context import SimulationContext, TargetStress
        from pydyn.dynamics import Simulation
        from pydyn.dynamics.ensembles.barostat import BarostatConfig
        from pydyn.dynamics.ensembles.npt import MTTKNPT
        from pydyn.dynamics.ensembles.verlet import VelocityVerlet
        from pydyn.forces import EMTForceModel, ForceEvaluator, LinearCombinationForceModel
        from pydyn.neighbors.cuda_neighbor import CudaNeighborList
        from pydyn.state import State
        from pygas.pydyn import PyGASForceModel

        state = State()
        state.from_atoms(Atoms("H2", positions=[[3.9, 5, 5], [6.1, 5, 5]], cell=[10, 10, 10], pbc=True))
        state.p = cp.asarray([[0.3, 0.2, 0.1], [-0.3, -0.2, -0.1]], dtype=cp.float64)
        config = SamplingConfig("wtmetad", (1, 1), 1, 3.0, 8, history_capacity=8, deposit_interval=2)
        bias = PyGASForceModel(artifact, config, CudaNeighborList(2, 8, 3.0), backend=backend, log_dir=log_dir)
        physical = EMTForceModel()
        combined = LinearCombinationForceModel({"physical": physical, "bias": bias},
                                               {"physical": 1.0, "bias": bias_weight})
        evaluator = ForceEvaluator.from_model(combined)
        if ensemble == "npt":
            stress = TargetStress.constant({"x": 0.0, "y": 0.0, "z": 0.0})
            context = SimulationContext(target_temp=300.0, target_stress=stress,
                                        constraints=[RemoveCOMMomentum()])
            integrator = MTTKNPT(0.1, BarostatConfig.iso(1.0), evaluator)
        else:
            context = SimulationContext()
            integrator = VelocityVerlet(evaluator)
        sim = Simulation(state, context, 0.0001, [], integrator, hooks=[bias])
        return sim, bias, physical, evaluator

    def test_prepared_force_packet_refreshes_at_unchanged_geometry(self):
        import cupy as cp
        from pygas.pydyn import save_checkpoint

        sim, bias, _, evaluator = self.create_sim(CartesianWTMetaD(), backend="eager")
        sim.state.p.fill(0)
        before = sim.state.r.copy()
        evaluator.registry.default_model.set_weights({"physical": 0.0, "bias": 0.0})
        report = sim.prepare(backend="device")
        self.assertIn(report["execution_type"], ("hybrid", "fallback"))
        sim.run(3)
        cp.testing.assert_array_equal(sim.state.r, before)
        self.assertEqual(bias.runtime.last_step, 3)
        self.assertEqual(bias.runtime.model_calls, 4)
        self.assertEqual(bias.runtime.state["saved_cv_nums"].item(), 1)
        with TemporaryDirectory() as directory:
            path = Path(directory) / "checkpoint.pt"
            sim.dt *= 2
            with self.assertRaisesRegex(ValueError, "Changing timestep"):
                save_checkpoint(sim, path, physical_id="ASE EMT defaults")
            self.assertFalse(path.exists())

    def test_deposition_and_exact_force_replay(self):
        import cupy as cp
        from pydyn.forces.properties import FORCES, POTENTIAL_ENERGY, VIRIAL
        from pygas.pydyn import load_checkpoint, save_checkpoint

        with TemporaryDirectory() as directory:
            root = Path(directory)
            artifact = root / "wtmetad.pt"
            torch.jit.script(CartesianWTMetaD().double().eval()).save(str(artifact))
            legacy = root / "old-checkpoint.json"
            legacy.write_text('{"schema": "pydyn-pygas-pair-v1"}', encoding="utf-8")
            cases = (("eager", CartesianWTMetaD(), "nve"),
                     ("torchscript", CartesianWTMetaD(), "nve"),
                     ("torchscript", artifact, "npt"))
            for index, (backend, model, ensemble) in enumerate(cases):
                with self.subTest(backend=backend, ensemble=ensemble, file=isinstance(model, Path)):
                    log_dir = root / str(index)
                    sim, bias, physical, evaluator = self.create_sim(
                        model, backend=backend, ensemble=ensemble, log_dir=log_dir,
                    )
                    sim.run(2)
                    self.assertEqual(bias.runtime.last_step, 2)
                    self.assertEqual(bias.runtime.model_calls, 3)
                    self.assertEqual(bias.runtime.state["saved_cv_nums"].item(), 1)
                    props = [POTENTIAL_ENERGY, FORCES, VIRIAL]
                    total = evaluator.compute(sim.state, sim.conditions, props)
                    for prop in props:
                        cp.testing.assert_array_equal(total[prop], physical.results[prop] + 0.75 * bias.results[prop])
                    checkpoint = save_checkpoint(sim, root / "checkpoint.pt", physical_id="ASE EMT defaults")
                    wrong, *_ = self.create_sim(model, backend=backend, ensemble=ensemble, bias_weight=1.0)
                    with self.assertRaisesRegex(ValueError, "potential"):
                        load_checkpoint(wrong, checkpoint, physical_id="ASE EMT defaults")
                    resumed_log_dir = root / f"{index}-resumed"
                    resumed, restored_bias, _, next_evaluator = self.create_sim(
                        model, backend=backend, ensemble=ensemble, log_dir=resumed_log_dir,
                    )
                    with self.assertRaisesRegex(ValueError, r"pydyn\.bias\.load_checkpoint"):
                        load_checkpoint(resumed, legacy, physical_id="ASE EMT defaults")
                    load_checkpoint(resumed, checkpoint, physical_id="ASE EMT defaults")
                    resumed.initialize()
                    cp.testing.assert_array_equal(resumed.state.p, sim.state.p)
                    resumed.invalidate_caches()
                    replayed = next_evaluator.compute(resumed.state, resumed.conditions, props)
                    for prop in props:
                        cp.testing.assert_array_equal(total[prop], replayed[prop])
                    self.assertEqual(restored_bias.runtime.model_calls, 0)
                    resumed.run(2)
                    sim.run(2)
                    # Two successor steps cross a second hill deposition.
                    self.assertEqual(restored_bias.runtime.model_calls, 2)
                    self.assertEqual(restored_bias.runtime.revision, 5)
                    self.assertEqual(restored_bias.runtime.state["saved_cv_nums"].item(), 2)
                    self.assertEqual((resumed_log_dir / "GASCVsteps.txt").read_text().splitlines(),
                                     ["#! FIELDS step", "3", "4"])
                    self.assertEqual(len((resumed_log_dir / "GASGaussian.txt").read_text().splitlines()), 1)
                    for field in ("r", "p", "box"):
                        cp.testing.assert_array_equal(getattr(resumed.state, field), getattr(sim.state, field))
                    self.assertEqual((resumed.step_count, resumed.time), (sim.step_count, sim.time))
                    for name, extension in sim.state.iter_extensions():
                        restored_extension = resumed.state.get_extension(name, required=True)
                        for field, value in vars(extension).items():
                            restored_value = getattr(restored_extension, field)
                            if isinstance(value, cp.ndarray):
                                cp.testing.assert_array_equal(restored_value, value)
                            else:
                                self.assertEqual(restored_value, value)
                    for name, tensor in bias.runtime.state.items():
                        torch.testing.assert_close(restored_bias.runtime.state[name], tensor, rtol=0, atol=0)


if __name__ == "__main__":
    unittest.main()
