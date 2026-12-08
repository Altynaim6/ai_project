from types import SimpleNamespace

import numpy as np
import torch
from torch_geometric.nn import SAGEConv
from torch.utils.data import DataLoader

from src.evaluate_swat_graph_ablation import evaluation_errors
from src.train_swat_graph_ablation import GeometricForecast, dependency_graph, lagged_changes
from src.train_swat_v2 import channel_errors
from src.window_dataset import SwatForecastWindowDataset


def test_pyg_mean_aggregation_matches_dense_directed_reference():
    inputs = torch.tensor([[[1.], [3.], [9.]], [[2.], [6.], [18.]]])
    edges = torch.tensor([[0, 1, 2], [2, 2, 1]])
    conv = SAGEConv(1, 1, aggr="mean", bias=False)
    with torch.no_grad():
        conv.lin_l.weight.fill_(1)
        conv.lin_r.weight.fill_(1)
    dense = torch.tensor([[0., 0., 0.], [0., 0., 1.], [0.5, 0.5, 0.]])
    torch.testing.assert_close(conv(inputs, edges), inputs + dense @ inputs)
    empty = torch.empty((2, 0), dtype=torch.long)
    torch.testing.assert_close(conv(inputs, empty), inputs)


def test_dependency_ranking_uses_only_train_at_fixed_degree():
    rng = np.random.default_rng(42)
    def sample():
        increments = rng.normal(size=(80, 3))
        return SimpleNamespace(
            numeric=increments.cumsum(axis=0),
            categorical=rng.integers(0, 3, size=(80, 1)),
            timestamps=np.datetime64("2016-01-01") + np.arange(80).astype("timedelta64[s]"),
        )
    train = sample()
    first = dependency_graph(train, sample(), degrees=(1,))
    second = dependency_graph(train, sample(), degrees=(1,))
    assert first["arcs"] == second["arcs"]
    assert all(source < 3 and source != target for source, target in first["arcs"])
    train.timestamps[40:] += np.timedelta64(2, "s")
    x, y = lagged_changes(train)
    assert len(x) == len(y) == 76


def test_cached_spatial_tokens_match_direct_window_inference(tmp_path):
    path = tmp_path / "test.npz"
    np.savez(path, numeric=np.arange(20, dtype=np.float32).reshape(10, 2),
             categorical=(np.arange(10) % 3).astype(np.uint8)[:, None],
             timestamps=np.datetime64("2016-01-01") + np.arange(10).astype("timedelta64[s]"))
    dataset = SwatForecastWindowDataset(path, sequence_length=3)
    graph = {"sensor_columns": ["a", "b"], "actuator_columns": ["c"], "arcs": [[0, 2], [1, 0]]}
    config = {"sequence_length": 3, "categorical_persistence_bias": 4.0, "num_layers": 2}
    for family in ("gnn", "hybrid"):
        model = GeometricForecast(family, graph, 16, config)
        with torch.no_grad():
            model.backbone.numeric_head.weight.fill_(0.01)
        expected = channel_errors(model, DataLoader(dataset, batch_size=4))
        np.testing.assert_allclose(evaluation_errors(model, dataset, 4), expected, atol=1e-6, rtol=1e-5)
