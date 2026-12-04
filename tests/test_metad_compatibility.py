"""Analytic reference for the original Gaussian hill and accepted-step contract."""
import math

import pytest
import torch

from pygas.base.analysis import load_fes_config
from pygas.base.bias import MetaDGaussianBias, WTMetaDGaussianBias
from pygas.base.combine import MetaDProcedure, WTMetaDProcedure
from pygas.base.neighbor import PCVectorLB


SIGMA = 0.23
HEIGHT = 0.017
TEMPERATURE = 300.0
GAMMA = 8.0
KB = 8.617343e-5  # eV/K in the original WTMetaD implementation


def test_fes_config_requires_grid_bins(tmp_path):
    config = tmp_path / "fes.yaml"
    config.write_text("grid_min: [0]\ngrid_max: [1]\ngrid_num: [20]\n", encoding="utf-8")
    with pytest.raises(ValueError, match="missing required key: grid_bins"):
        load_fes_config(config)


class PairHills(WTMetaDProcedure):
    def __init__(self, kind, internal=None, cast_history=True):
        super().__init__(cv_internal_dtype=internal, cast_history_internal_dtype=cast_history)
        self.cv_dim = 1
        self.vectors = PCVectorLB()
        settings = dict(sigma=torch.tensor([SIGMA], dtype=torch.float64),
                        weight=torch.tensor([HEIGHT], dtype=torch.float64),
                        scale=torch.ones(1, dtype=torch.float64))
        if kind is not MetaDGaussianBias:
            settings.update(temp=TEMPERATURE, bias_factor=GAMMA)
        self.hills = kind(**settings)

    def _cal_bias(self, pos, cell, side_array, cv_traj, bias_traj):
        vectors = self.vectors(pos, cell, side_array)
        cv = torch.linalg.vector_norm(vectors, dim=1).mean().reshape(1)
        return self.hills(cv, cv_traj, bias_traj), cv.detach()


class PairOrdinary(MetaDProcedure):
    """Original hand-written, four-argument _cal_bias extension point."""

    def __init__(self, internal=None):
        super().__init__(cv_internal_dtype=internal)
        self.cv_dim = 1
        self.vectors = PCVectorLB()
        self.hills = MetaDGaussianBias(torch.tensor([SIGMA], dtype=torch.float64),
                                       torch.tensor([HEIGHT], dtype=torch.float64),
                                       torch.ones(1, dtype=torch.float64))

    def _cal_bias(self, pos, cell, side_array, cv_traj):
        cv = torch.linalg.vector_norm(self.vectors(pos, cell, side_array), dim=1).mean().reshape(1)
        return self.hills.calculate_ord_bias(cv, cv_traj).sum(), cv.detach()


def geometry(step):
    cell = torch.tensor([[8.0, 0.6, 0.2], [0.2, 9.0, 0.4], [0.1, 0.2, 10.0]],
                        dtype=torch.float64)
    vector = torch.tensor([0.9 + 0.036 * step, 0.42, -0.27 + 0.013 * step],
                          dtype=torch.float64)
    first = torch.tensor([2.0, 1.75, 2.5], dtype=torch.float64)
    positions = torch.stack([first, first + cell[0] + vector])
    return positions, cell, torch.tensor([[0, 1], [1, 0]]), vector


@pytest.mark.parametrize("model_factory,mode", [(PairOrdinary, "metad"),
                                                 (lambda: PairHills(MetaDGaussianBias), "metad"),
                                                 (lambda: PairHills(WTMetaDGaussianBias), "wtmetad")],
                         ids=["handwritten-metad", "graph-style-metad", "wtmetad"])
@pytest.mark.parametrize("backend", ["eager", "torchscript"])
def test_committed_gaussians_produce_analytic_values_and_box_forces(model_factory, mode, backend):
    from pygas.runtime import BiasRuntime, SamplingConfig

    config = SamplingConfig(mode, (6, 6), 1, 3.0, 4, history_capacity=4, deposit_interval=2)
    model = model_factory()
    runtime = BiasRuntime(model, config, backend=backend, device="cpu")
    hills = []
    for step in range(10):
        positions, cell, edges, vector = geometry(step)
        distance = vector.norm().item()
        reference, slope = 0.0, 0.0
        for centre, deposited_bias in hills:
            delta = distance - centre
            value = HEIGHT * math.exp(-0.5 * (delta / SIGMA) ** 2)
            if mode == "wtmetad":
                value *= math.exp(-deposited_bias / (KB * TEMPERATURE * (GAMMA - 1)))
            reference += value
            slope -= value * delta / SIGMA ** 2
        force = (slope / distance) * vector
        virial = -torch.outer(vector, force).flatten()[[0, 4, 8, 1, 2, 5, 3, 6, 7]]
        if step == 4:
            # Speculation on the deposition step must not add a second hill.
            runtime.evaluate(positions + torch.tensor([[0.0], [0.015]]), cell, edges)
        sample = runtime.evaluate(positions, cell, edges)
        assert sample.values["cv_now"].item() == pytest.approx(distance, abs=1e-13)
        assert sample.values["bias"].item() == pytest.approx(reference, abs=1e-13)
        torch.testing.assert_close(sample.values["forces"], torch.stack([force, -force]),
                                   rtol=1e-12, atol=1e-13)
        torch.testing.assert_close(sample.values["virial"], virial, rtol=1e-12, atol=1e-13)
        runtime.commit(sample)
        if step > 0 and step % 2 == 0:
            hills.append((distance, reference))
        n = len(hills)
        assert runtime.state["saved_cv_nums"].item() == n
        if n:
            records = torch.tensor(hills, dtype=torch.float64)
            torch.testing.assert_close(runtime.state["cv_traj"][:n, 0], records[:, 0])
            torch.testing.assert_close(runtime.state["bias_traj"][:n], records[:, 1])
        if step in (3, 4):
            checkpoint = runtime.state_dict()
            runtime = BiasRuntime(model, config, backend=backend, device="cpu")
            runtime.load_state_dict(checkpoint)
    with pytest.raises(OverflowError):
        runtime.evaluate(positions, cell, edges)
    assert runtime.last_step == 9
    assert runtime.state["saved_cv_nums"].item() == 4
