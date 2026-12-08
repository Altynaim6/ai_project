import pytest
import torch

from src.benchmark_latency import anomaly_score, forecast, latency_summary


def test_latency_statistics_convert_seconds_to_milliseconds():
    result = latency_summary([0.001, 0.002, 0.003])
    assert result["samples"] == 3
    assert result["median_ms"] == 2
    assert result["p95_ms"] == pytest.approx(2.9)
    assert result["p99_ms"] == pytest.approx(2.98)
    assert result["max_ms"] == 3


def test_persistence_forecasts_from_history_before_scoring_target():
    history = torch.tensor([[[4., 1., 0., 0.], [6., 0., 0., 1.]]])
    predicted, states = forecast(None, history, 1)
    assert predicted.item() == 6 and states.item() == 2
    assert anomaly_score(predicted, states, torch.tensor([8.]), torch.tensor([1])) == 5
