import math

import pytest
import torch

from pygas.base.bias import MetaDGaussianGridBias, WTMetaDGaussianGridBias


def _sampled_grid(sigma: torch.Tensor, weight: float, grid_min: torch.Tensor):
    spacing = torch.ones(2, dtype=torch.float64)
    axis = torch.arange(5, dtype=torch.float64)
    cv0 = grid_min[0] + axis
    cv1 = grid_min[1] + axis
    delta0 = cv0[:, None] / sigma[0]
    delta1 = cv1[None, :] / sigma[1]
    value = weight * torch.exp(-0.5 * (delta0**2 + delta1**2))
    gradient0 = -cv0[:, None] / sigma[0] ** 2 * value
    gradient1 = -cv1[None, :] / sigma[1] ** 2 * value
    return torch.stack((value, gradient0, gradient1)), spacing


def _update_kernel(sigma: torch.Tensor):
    axis = torch.arange(-2, 3, dtype=torch.long)
    offset0, offset1 = torch.meshgrid(axis, axis, indexing="ij")
    offsets = torch.stack((offset0.reshape(-1), offset1.reshape(-1)), dim=1)
    delta0 = offset0.to(torch.float64) / sigma[0]
    delta1 = offset1.to(torch.float64) / sigma[1]
    value = torch.exp(-0.5 * (delta0**2 + delta1**2))
    gradient0 = -offset0.to(torch.float64) / sigma[0] ** 2 * value
    gradient1 = -offset1.to(torch.float64) / sigma[1] ** 2 * value
    return offsets, torch.stack((value, gradient0, gradient1)).reshape(3, -1)


def test_metad_grid_updates_append_only_history_and_is_scriptable(tmp_path):
    sigma = torch.tensor([1.0, 1.0], dtype=torch.float64)
    grid_min = torch.tensor([-2.0, -2.0], dtype=torch.float64)
    offsets, kernel = _update_kernel(sigma)
    module = MetaDGaussianGridBias(
        sigma=sigma,
        weight=torch.tensor([2.0], dtype=torch.float64),
        scale=torch.ones(2, dtype=torch.float64),
        grid_min=grid_min,
        grid_spacing=torch.ones(2, dtype=torch.float64),
        initial_grid=torch.zeros((3, 5, 5), dtype=torch.float64),
        update_offsets=offsets,
        update_kernel=kernel,
        initial_history_size=0,
    )
    scripted = torch.jit.script(module)
    path = tmp_path / "grid.pt"
    torch.jit.save(scripted, path)
    loaded = torch.jit.load(path)
    cv = torch.zeros(2, dtype=torch.float64, requires_grad=True)
    value = loaded(
        cv,
        torch.zeros((1, 2), dtype=torch.float64),
        torch.zeros(1, dtype=torch.float64),
    )
    gradient = torch.autograd.grad(value, cv)[0]
    assert torch.allclose(value, torch.tensor(2.0, dtype=torch.float64))
    assert torch.equal(gradient, torch.zeros_like(gradient))


def test_wtmetad_grid_static_value_and_gradient_match_sampled_field():
    sigma = torch.tensor([1.0, 1.0], dtype=torch.float64)
    grid_min = torch.tensor([-2.0, -2.0], dtype=torch.float64)
    grid, spacing = _sampled_grid(sigma, 2.0, grid_min)
    offsets, kernel = _update_kernel(sigma)
    module = WTMetaDGaussianGridBias(
        sigma=sigma,
        weight=torch.tensor([2.0], dtype=torch.float64),
        scale=torch.ones(2, dtype=torch.float64),
        temp=300.0,
        bias_factor=10.0,
        grid_min=grid_min,
        grid_spacing=spacing,
        initial_grid=grid,
        update_offsets=offsets,
        update_kernel=kernel,
        initial_history_size=1,
    )
    cv = torch.tensor([0.25, -0.25], dtype=torch.float64, requires_grad=True)
    value = module(
        cv,
        torch.zeros((1, 2), dtype=torch.float64),
        torch.zeros(1, dtype=torch.float64),
    )
    gradient = torch.autograd.grad(value, cv)[0]
    exact_value = 2.0 * math.exp(-0.5 * float(torch.sum(cv.detach() ** 2)))
    exact_gradient = -cv.detach() * exact_value
    assert abs(float(value.detach()) - exact_value) < 0.3
    assert torch.allclose(gradient, exact_gradient, atol=0.21, rtol=0.0)


def _grid_kwargs():
    sigma = torch.ones(2, dtype=torch.float64)
    offsets, kernel = _update_kernel(sigma)
    return {
        "sigma": sigma,
        "weight": torch.tensor([2.0], dtype=torch.float64),
        "scale": torch.ones(2, dtype=torch.float64),
        "grid_min": torch.tensor([-2.0, -2.0], dtype=torch.float64),
        "grid_spacing": torch.ones(2, dtype=torch.float64),
        "initial_grid": torch.zeros((3, 5, 5), dtype=torch.float64),
        "update_offsets": offsets,
        "update_kernel": kernel,
        "initial_history_size": 0,
    }


@pytest.mark.parametrize("scale", [[0.0, 1.0], [1.0, 0.0], [float("nan"), 1.0], [1.0, float("inf")]])
def test_grid_rejects_disabled_or_nonfinite_scale(scale):
    kwargs = _grid_kwargs()
    kwargs["scale"] = torch.tensor(scale, dtype=torch.float64)
    with pytest.raises(ValueError, match="finite, nonzero scale"):
        MetaDGaussianGridBias(**kwargs)


def test_grid_accepts_finite_nonzero_scale_as_enabled_flags():
    kwargs = _grid_kwargs()
    kwargs["scale"] = torch.tensor([-1.0, 2.0], dtype=torch.float64)
    model = MetaDGaussianGridBias(**kwargs)
    assert torch.equal(model.scale, kwargs["scale"])


@pytest.mark.parametrize("spacing", [[0.0, 1.0], [-1.0, 1.0], [float("nan"), 1.0], [1.0, float("inf")]])
def test_grid_rejects_invalid_spacing(spacing):
    kwargs = _grid_kwargs()
    kwargs["grid_spacing"] = torch.tensor(spacing, dtype=torch.float64)
    with pytest.raises(ValueError, match="positive finite spacing"):
        MetaDGaussianGridBias(**kwargs)


@pytest.mark.parametrize("grid_cls", [MetaDGaussianGridBias, WTMetaDGaussianGridBias])
@pytest.mark.parametrize("cv", [[-2.01, 0.0], [2.01, 0.0], [0.0, -2.01], [0.0, 2.01], [float("nan"), 0.0], [0.0, float("inf")]])
def test_serialized_grid_rejects_outside_cv_before_history_updates(tmp_path, grid_cls, cv):
    kwargs = _grid_kwargs()
    if grid_cls is WTMetaDGaussianGridBias:
        kwargs.update(temp=300.0, bias_factor=10.0)
    path = tmp_path / "bounded-grid.pt"
    torch.jit.save(torch.jit.script(grid_cls(**kwargs)), path)
    model = torch.jit.load(path)
    with pytest.raises((RuntimeError, torch.jit.Error), match="outside the configured grid bounds"):
        model(
            torch.tensor(cv, dtype=torch.float64),
            torch.zeros((1, 2), dtype=torch.float64),
            torch.zeros(1, dtype=torch.float64),
        )
    assert model.cached_history_size == 0
    assert model.grid_update_count == 0
    assert torch.count_nonzero(model.grid) == 0


@pytest.mark.parametrize("cv", [[-2.0, -2.0], [2.0, 2.0], [-2.0, 2.0], [2.0, -2.0]])
def test_grid_accepts_closed_bounds(cv):
    model = torch.jit.script(MetaDGaussianGridBias(**_grid_kwargs()))
    value = model(
        torch.tensor(cv, dtype=torch.float64, requires_grad=True),
        torch.empty((0, 2), dtype=torch.float64),
        torch.empty(0, dtype=torch.float64),
    )
    assert torch.isfinite(value)


def test_grid_rejects_outside_new_hill_before_any_grid_mutation():
    model = torch.jit.script(MetaDGaussianGridBias(**_grid_kwargs()))
    with pytest.raises((RuntimeError, torch.jit.Error), match="outside the configured grid bounds"):
        model(
            torch.zeros(2, dtype=torch.float64),
            torch.tensor([[0.0, 0.0], [2.01, 0.0]], dtype=torch.float64),
            torch.zeros(2, dtype=torch.float64),
        )
    assert model.cached_history_size == 0
    assert model.grid_update_count == 0
    assert torch.count_nonzero(model.grid) == 0
