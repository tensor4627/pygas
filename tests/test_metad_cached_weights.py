from __future__ import annotations

import pytest
import torch

from base.bias import WTMetaDGaussianBias, WTMetaDGaussianCachedWeightsBias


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
