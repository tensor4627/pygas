from __future__ import annotations

import pytest
import torch

from base.bias import WTMetaDGaussianBias, WTMetaDGaussianCachedHistoryBias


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
