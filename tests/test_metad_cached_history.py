from __future__ import annotations

import pytest
import torch

from pygas.base.bias import WTMetaDGaussianBias, WTMetaDGaussianCachedHistoryBias


def test_cached_history_converts_once_and_matches_internal_float32_exact() -> None:
    sigma = torch.tensor([0.15, 0.10], dtype=torch.float64)
    common = {
        "sigma": sigma,
        "weight": torch.tensor([0.8192], dtype=torch.float64),
        "scale": torch.ones(2, dtype=torch.float64),
        "temp": 300.0,
        "bias_factor": 16000.0,
    }
    exact = torch.jit.script(WTMetaDGaussianBias(**common))
    cached = torch.jit.script(WTMetaDGaussianCachedHistoryBias(**common))
    cv = torch.tensor([5.0, 9.0], dtype=torch.float32)
    history64 = torch.tensor([[5.0, 9.0], [5.1, 9.1]], dtype=torch.float64)
    bias64 = torch.tensor([0.0, 0.2], dtype=torch.float64)
    expected = exact(cv, history64.float(), bias64.float())

    assert cached(cv, history64, bias64).item() == pytest.approx(expected.item(), rel=1.0e-7)
    assert cached(cv, history64, bias64).item() == pytest.approx(expected.item(), rel=1.0e-7)
    assert cached.cached_cv_traj.dtype == torch.float32
    assert cached.cached_tempering.dtype == torch.float32
    assert cached.history_refresh_count == 1


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_reset_cached_history_before_save_accepts_a_different_prefix(tmp_path, dtype) -> None:
    common = {
        "sigma": torch.tensor([0.15, 0.10], dtype=torch.float64),
        "weight": torch.tensor([0.8192], dtype=torch.float64),
        "scale": torch.ones(2, dtype=torch.float64),
        "temp": 300.0,
        "bias_factor": 10.0,
    }
    exact = torch.jit.script(WTMetaDGaussianBias(**common))
    cached = torch.jit.script(WTMetaDGaussianCachedHistoryBias(**common))
    cv = torch.tensor([5.0, 9.0], dtype=dtype)
    old_history = torch.tensor([[5.0, 9.0], [5.1, 9.1]], dtype=torch.float64)
    cached(cv, old_history, torch.zeros(2, dtype=torch.float64))
    assert cached.history_refresh_count == 1

    cached.reset_cache()
    assert cached.cached_history_size == -1
    assert cached.history_refresh_count == 0
    assert cached.cached_cv_traj.shape == (0, 2)
    assert cached.cached_tempering.numel() == 0
    path = tmp_path / "cached-history.pt"
    torch.jit.save(cached, path)
    loaded = torch.jit.load(path)
    assert loaded.cached_history_size == -1

    new_history = torch.tensor([[5.2, 9.0], [4.9, 9.1]], dtype=torch.float64)
    new_bias = torch.tensor([0.5, 0.8], dtype=torch.float64)
    actual_cv = cv.clone().requires_grad_(True)
    expected_cv = cv.clone().requires_grad_(True)
    actual = loaded(actual_cv, new_history, new_bias)
    expected = exact(expected_cv, new_history.to(dtype), new_bias.to(dtype))
    tolerance = 1.0e-6 if dtype == torch.float32 else 1.0e-14
    assert torch.allclose(actual, expected, rtol=tolerance, atol=tolerance)
    assert torch.allclose(
        torch.autograd.grad(actual, actual_cv)[0],
        torch.autograd.grad(expected, expected_cv)[0],
        rtol=tolerance,
        atol=tolerance,
    )
    assert loaded.history_refresh_count == 1
    assert loaded.cached_cv_traj.dtype == dtype
    loaded.reset_cache()
    assert loaded.cached_history_size == -1
    assert loaded.cached_cv_traj.shape == (0, 2)
