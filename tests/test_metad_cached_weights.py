from __future__ import annotations

import pytest
import torch

from pygas.base.bias import WTMetaDGaussianBias, WTMetaDGaussianCachedWeightsBias


def test_cached_wt_weights_are_exact_and_refresh_only_when_history_grows() -> None:
    kwargs = {
        "sigma": torch.tensor([0.15, 0.10], dtype=torch.float64),
        "weight": torch.tensor([0.8192], dtype=torch.float64),
        "scale": torch.ones(2, dtype=torch.float64),
        "temp": 300.0,
        "bias_factor": 16000.0,
    }
    exact = torch.jit.script(WTMetaDGaussianBias(**kwargs))
    cached = torch.jit.script(WTMetaDGaussianCachedWeightsBias(**kwargs))
    cv = torch.tensor([5.0, 9.0], dtype=torch.float64)
    history = torch.tensor([[5.0, 9.0], [5.1, 9.1]], dtype=torch.float64)
    bias = torch.tensor([0.0, 0.2], dtype=torch.float64)

    expected = exact(cv, history, bias)
    assert cached(cv, history, bias).item() == pytest.approx(expected.item(), rel=1.0e-14)
    assert cached(cv, history, bias).item() == pytest.approx(expected.item(), rel=1.0e-14)
    assert cached.weight_refresh_count == 1

    history = torch.cat((history, torch.tensor([[5.2, 9.0]], dtype=torch.float64)))
    bias = torch.cat((bias, torch.tensor([0.4], dtype=torch.float64)))
    expected = exact(cv, history, bias)
    assert cached(cv, history, bias).item() == pytest.approx(expected.item(), rel=1.0e-14)
    assert cached.weight_refresh_count == 2


def test_reset_cached_weights_before_save_accepts_a_different_prefix(tmp_path) -> None:
    common = {
        "sigma": torch.tensor([0.15, 0.10], dtype=torch.float64),
        "weight": torch.tensor([0.8192], dtype=torch.float64),
        "scale": torch.ones(2, dtype=torch.float64),
        "temp": 300.0,
        "bias_factor": 10.0,
    }
    exact = torch.jit.script(WTMetaDGaussianBias(**common))
    cached = torch.jit.script(WTMetaDGaussianCachedWeightsBias(**common))
    cv = torch.tensor([5.0, 9.0], dtype=torch.float64)
    old_history = torch.tensor([[5.0, 9.0], [5.1, 9.1]], dtype=torch.float64)
    cached(cv, old_history, torch.zeros(2, dtype=torch.float64))
    assert cached.weight_refresh_count == 1

    cached.reset_cache()
    assert cached.cached_history_size == -1
    assert cached.weight_refresh_count == 0
    assert cached.cached_tempering.numel() == 0
    path = tmp_path / "cached-weights.pt"
    torch.jit.save(cached, path)
    loaded = torch.jit.load(path)
    assert loaded.cached_history_size == -1

    new_history = torch.tensor([[5.2, 9.0], [4.9, 9.1]], dtype=torch.float64)
    new_bias = torch.tensor([0.5, 0.8], dtype=torch.float64)
    actual_cv = cv.clone().requires_grad_(True)
    expected_cv = cv.clone().requires_grad_(True)
    actual = loaded(actual_cv, new_history, new_bias)
    expected = exact(expected_cv, new_history, new_bias)
    assert torch.allclose(actual, expected, rtol=1.0e-14, atol=1.0e-14)
    assert torch.allclose(
        torch.autograd.grad(actual, actual_cv)[0],
        torch.autograd.grad(expected, expected_cv)[0],
        rtol=1.0e-14,
        atol=1.0e-14,
    )
    assert loaded.weight_refresh_count == 1
    loaded.reset_cache()
    assert loaded.cached_history_size == -1
    assert loaded.cached_tempering.numel() == 0
