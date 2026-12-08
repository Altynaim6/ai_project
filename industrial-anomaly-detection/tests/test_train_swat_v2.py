import numpy as np
import torch

from src.evaluate_swat_v2 import mean_contributions
from src.train_swat_v2 import ResidualForecast, aggregate, calibrate, channel_errors


def test_initial_residual_model_is_exact_persistence():
    graph = {"sensor_columns": ["FIT101"], "actuator_columns": ["MV101"], "edges": [[0, 1]]}
    config = {"sequence_length": 2, "categorical_persistence_bias": 4.0, "num_layers": 2}
    windows = torch.tensor([[[2., 1., 0., 0.], [4., 0., 1., 0.]]])
    for family in ("transformer", "gcn", "hybrid"):
        model = ResidualForecast(family, graph, 32, config).eval()
        with torch.inference_mode():
            predicted, logits = model(windows)
        assert predicted.item() == 4
        assert logits.argmax(-1).item() == 1


def test_normalization_and_candidate_thresholds_are_calibration_only():
    config = {"scale_floor": 1e-6, "top_k": 1, "quantile": 0.99}
    calibration = np.array([[1., 1.], [2., 1.], [4., 1.]])
    low = calibrate(calibration, np.zeros((2, 2)), config)
    high = calibrate(calibration, np.full((2, 2), 1000.), config)
    assert low["mean"] == high["mean"]
    assert low["scale"] == high["scale"]
    assert low["scale"][1] == 1e-6
    for mode in ("mean", "top_k"):
        scores = aggregate(calibration, np.array(low["mean"]), np.array(low["scale"]), mode, 1)
        assert low["candidates"][mode]["threshold"] == high["candidates"][mode]["threshold"]
        assert low["candidates"][mode]["threshold"] == np.quantile(scores, 0.99)


def test_channel_contributions_reconstruct_aggregate_in_both_modes():
    errors = np.array([[0., 3., 9.], [1., 2., 1.]])
    mean = np.array([1., 2., 3.])
    scale = np.array([1., 2., 3.])
    for mode in ("mean", "top_k"):
        expected = aggregate(errors, mean, scale, mode, 2).mean()
        np.testing.assert_allclose(mean_contributions(errors, mean, scale, mode, 2).sum(), expected)


def test_persistence_channel_errors_without_a_model():
    windows = torch.tensor([[[2., 1., 0., 0.], [4., 0., 1., 0.]]])
    result = channel_errors(None, [(windows, torch.tensor([[6.]]), torch.tensor([[0]]))])
    np.testing.assert_array_equal(result, [[4., 1.]])
