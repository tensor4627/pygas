from __future__ import annotations

import io

import pytest
import torch

from base.bias import (
    MetaDGaussianCutoffBias,
    MetaDGaussianNeighborListBias,
    WTMetaDGaussianBias,
    WTMetaDGaussianCutoffBias,
    WTMetaDGaussianNeighborListBias,
)


DTYPE = torch.float64


def parameters() -> dict[str, torch.Tensor]:
    return {
        "sigma": torch.tensor([0.15, 0.10], dtype=DTYPE),
        "weight": torch.tensor([0.8192], dtype=DTYPE),
        "scale": torch.ones(2, dtype=DTYPE),
    }


def test_cutoff_factor_is_sigma_normalized_radius() -> None:
    model = torch.jit.script(
        MetaDGaussianCutoffBias(
            sigma=torch.ones(1, dtype=DTYPE),
            weight=torch.ones(1, dtype=DTYPE),
            scale=torch.ones(1, dtype=DTYPE),
            cutoff_factor=5.0,
        )
    )
    cv = torch.zeros(1, dtype=DTYPE)
    history = torch.tensor([[4.99], [5.01]], dtype=DTYPE)
    result = model(cv, history, torch.zeros(2, dtype=DTYPE))
    expected = torch.exp(torch.tensor(-0.5 * 4.99**2)).item()
    assert result.item() == pytest.approx(expected)


def test_wt_cutoff_uses_matching_bias_indices() -> None:
    model = torch.jit.script(
        WTMetaDGaussianCutoffBias(
            sigma=torch.ones(1, dtype=DTYPE),
            weight=torch.ones(1, dtype=DTYPE),
            scale=torch.ones(1, dtype=DTYPE),
            temp=300.0,
            bias_factor=10.0,
            cutoff_factor=5.0,
        )
    )
    cv = torch.zeros(1, dtype=DTYPE)
    history = torch.tensor([[0.0], [1.0], [10.0]], dtype=DTYPE)
    bias_history = torch.tensor([0.0, 0.2, 0.0], dtype=DTYPE)
    result = model(cv, history, bias_history)
    tempering = torch.exp(torch.tensor(-0.2 / (8.617343e-5 * 300.0 * 9.0)))
    expected = 1.0 + tempering * torch.exp(torch.tensor(-0.5))
    assert result.item() == pytest.approx(expected.item())


@pytest.mark.parametrize(
    "neighbor_cls,cutoff_cls,wt",
    [
        (MetaDGaussianNeighborListBias, MetaDGaussianCutoffBias, False),
        (WTMetaDGaussianNeighborListBias, WTMetaDGaussianCutoffBias, True),
    ],
)
def test_cached_neighbor_list_matches_full_scan_cutoff_and_rebuilds(
    neighbor_cls: type[torch.nn.Module],
    cutoff_cls: type[torch.nn.Module],
    wt: bool,
) -> None:
    kwargs: dict[str, object] = parameters()
    kwargs.update(cutoff_factor=5.0)
    if wt:
        kwargs.update(temp=300.0, bias_factor=16000.0)
    exact_cutoff = torch.jit.script(cutoff_cls(**kwargs))
    cached = torch.jit.script(neighbor_cls(**kwargs, skin_factor=1.0))

    history = torch.tensor(
        [[4.2, 8.8], [4.9, 9.0], [5.1, 9.1], [5.8, 10.0], [6.2, 11.0]],
        dtype=DTYPE,
    )
    bias_history = torch.linspace(0.0, 1.0, history.size(0), dtype=DTYPE)
    for cv in (
        torch.tensor([5.0, 9.0], dtype=DTYPE),
        torch.tensor([5.03, 9.02], dtype=DTYPE),
    ):
        expected = exact_cutoff(cv, history, bias_history)
        actual = cached(cv, history, bias_history)
        assert actual.item() == pytest.approx(expected.item(), rel=1.0e-13, abs=1.0e-13)
    assert cached.rebuild_count == 1

    moved = torch.tensor([5.16, 9.0], dtype=DTYPE)
    assert cached(moved, history, bias_history).item() == pytest.approx(
        exact_cutoff(moved, history, bias_history).item(), rel=1.0e-13, abs=1.0e-13
    )
    assert cached.rebuild_count == 2

    appended_history = torch.cat((history, torch.tensor([[5.2, 9.0]], dtype=DTYPE)))
    appended_bias = torch.cat((bias_history, torch.tensor([0.25], dtype=DTYPE)))
    assert cached(moved, appended_history, appended_bias).item() == pytest.approx(
        exact_cutoff(moved, appended_history, appended_bias).item(),
        rel=1.0e-13,
        abs=1.0e-13,
    )
    assert cached.rebuild_count == 3


def test_neighbor_list_survives_torchscript_round_trip() -> None:
    model = torch.jit.script(
        WTMetaDGaussianNeighborListBias(
            **parameters(),
            temp=300.0,
            bias_factor=16000.0,
            cutoff_factor=5.0,
            skin_factor=1.0,
        )
    )
    buffer = io.BytesIO()
    torch.jit.save(model, buffer)
    buffer.seek(0)
    loaded = torch.jit.load(buffer)
    cv = torch.tensor([5.0, 9.0], dtype=DTYPE, requires_grad=True)
    history = torch.tensor([[5.0, 9.0], [5.1, 9.0]], dtype=DTYPE)
    result = loaded(cv, history, torch.tensor([0.0, 0.2], dtype=DTYPE))
    result.backward()
    assert torch.isfinite(result)
    assert torch.isfinite(cv.grad).all()
    assert loaded.rebuild_count == 1


def test_five_sigma_cutoff_is_close_to_exact_wt_bias() -> None:
    kwargs = parameters()
    exact = WTMetaDGaussianBias(
        **kwargs, temp=300.0, bias_factor=16000.0, clamp_factor=5.0
    )
    cutoff = WTMetaDGaussianCutoffBias(
        **kwargs, temp=300.0, bias_factor=16000.0, cutoff_factor=5.0
    )
    generator = torch.Generator().manual_seed(11)
    history = torch.randn((20_000, 2), generator=generator, dtype=DTYPE)
    history = history * torch.tensor([0.3, 0.2], dtype=DTYPE) + torch.tensor(
        [5.0, 9.0], dtype=DTYPE
    )
    bias_history = torch.rand(20_000, generator=generator, dtype=DTYPE) * 800.0
    cv_exact = torch.tensor([5.0, 9.0], dtype=DTYPE, requires_grad=True)
    cv_cutoff = cv_exact.detach().clone().requires_grad_(True)
    exact_value = exact(cv_exact, history, bias_history)
    cutoff_value = cutoff(cv_cutoff, history, bias_history)
    exact_value.backward()
    cutoff_value.backward()
    assert abs(exact_value.item() - cutoff_value.item()) < 1.0e-3
    assert torch.linalg.vector_norm(cv_exact.grad - cv_cutoff.grad).item() < 0.05
