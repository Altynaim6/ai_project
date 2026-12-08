"""Fit a directed lagged graph and train 24 paired PyG configurations."""

import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
from sklearn.linear_model import Ridge
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, Subset
from torch_geometric.nn import SAGEConv

from src.config import PROJECT_ROOT, load_config
from src.train_swat_graph import build_graph
from src.train_swat_v2 import ResidualForecast, calibrate, channel_errors, fit, forecast_metrics
from src.window_dataset import SwatForecastWindowDataset


VARIANTS = ("identity", "stage", "random", "dependency")
FAMILIES = ("gnn", "hybrid")


def lagged_changes(dataset):
    sensors = np.diff(dataset.numeric, axis=0)
    actuator_changes = dataset.categorical[1:] != dataset.categorical[:-1]
    changes = np.column_stack([sensors, actuator_changes])
    continuous = np.diff(dataset.timestamps) == np.timedelta64(1, "s")
    pairs = continuous[:-1] & continuous[1:]
    return sensors[:-1][pairs], changes[1:][pairs]


def dependency_graph(train, validation, degrees=(1, 2, 4, 8)):
    """Rank by absolute lag-one correlation; select degree by held-out ridge error."""
    tx, ty = lagged_changes(train)
    vx, vy = lagged_changes(validation)
    center, scale = ty.mean(0, dtype=np.float64), ty.std(0, dtype=np.float64)
    active = np.flatnonzero(scale > 1e-8)
    xcenter, xscale = tx.mean(0, dtype=np.float64), tx.std(0, dtype=np.float64)
    sources = np.flatnonzero(xscale > 1e-8)
    tx = (tx[:, sources] - xcenter[sources]) / xscale[sources]
    vx = (vx[:, sources] - xcenter[sources]) / xscale[sources]
    ty = (ty[:, active] - center[active]) / scale[active]
    vy = (vy[:, active] - center[active]) / scale[active]
    correlations = tx.T @ ty / len(tx)
    ranked = np.argsort(-np.abs(correlations), axis=0, kind="stable")
    candidates = {}
    for degree in degrees:
        errors, edges = [], []
        for column, target in enumerate(active):
            indices = ranked[:, column]
            indices = indices[sources[indices] != target][:degree]
            predictor = Ridge(alpha=1.0).fit(tx[:, indices], ty[:, column])
            errors.append(np.mean((predictor.predict(vx[:, indices]) - vy[:, column]) ** 2))
            edges.extend([int(sources[i]), int(target)] for i in indices)
        candidates[degree] = {"validation_mse": float(np.mean(errors)), "arcs": edges}
    selected = min(degrees, key=lambda degree: candidates[degree]["validation_mse"])
    return {
        "method": "Absolute lag-one correlation of sensor differences with next sensor differences "
                  "or next actuator change indicators. Edges are predictive associations.",
        "selection": "Incoming edge count chosen by macro standardized ridge MSE on Normal validation",
        "degree": selected, "arcs": candidates[selected]["arcs"],
        "candidates": {degree: record["validation_mse"] for degree, record in candidates.items()},
        "constant_targets_omitted": int(len(scale) - len(active)),
    }


class GeometricBackbone(nn.Module):
    def __init__(self, family, graph, width, config):
        super().__init__()
        self.temporal = family == "hybrid"
        self.sensors = len(graph["sensor_columns"])
        self.actuators = len(graph["actuator_columns"])
        self.register_buffer("edge_index", torch.tensor(graph["arcs"], dtype=torch.long).reshape(-1, 2).T.contiguous())
        self.node_projection = nn.Linear(4, 4)
        self.graph_conv = SAGEConv(4, 4, aggr="mean")
        self.projection = nn.Linear((self.sensors + self.actuators) * 4, width)
        if self.temporal:
            self.position = nn.Parameter(torch.zeros(1, config["sequence_length"], width))
            block = nn.TransformerEncoderLayer(width, 4, 128, batch_first=True)
            self.encoder = nn.TransformerEncoder(block, config["num_layers"], enable_nested_tensor=False)
        self.numeric_head = nn.Linear(width, self.sensors)
        self.binary_head = nn.Linear(width, self.actuators * 3)

    def spatial_tokens(self, history):
        numeric = F.pad(history[..., :self.sensors].unsqueeze(-1), (0, 3))
        states = F.pad(history[..., self.sensors:].unflatten(-1, (self.actuators, 3)), (1, 0))
        local = self.node_projection(torch.cat([numeric, states], dim=-2)).relu()
        spatial = self.graph_conv(local, self.edge_index).relu()
        return self.projection(spatial.flatten(-2))

    def forecast_tokens(self, tokens):
        if self.temporal:
            length = tokens.shape[1]
            mask = torch.ones(length, length, dtype=torch.bool, device=tokens.device).triu(1)
            tokens = self.encoder(tokens + self.position[:, :length], mask=mask)
        last = tokens[:, -1]
        return self.numeric_head(last), self.binary_head(last).reshape(-1, self.actuators, 3)

    def forward(self, history):
        if not self.temporal:
            history = history[:, -1:]
        return self.forecast_tokens(self.spatial_tokens(history))


class GeometricForecast(ResidualForecast):
    def __init__(self, family, graph, width, config):
        nn.Module.__init__(self)
        self.sensors = len(graph["sensor_columns"])
        self.sequence_length = config["sequence_length"]
        self.bias = config["categorical_persistence_bias"]
        self.backbone = GeometricBackbone(family, graph, width, config)
        for head in (self.backbone.numeric_head, self.backbone.binary_head):
            nn.init.zeros_(head.weight)
            nn.init.zeros_(head.bias)


def main():
    config = {**load_config()["swat_v2"], "width": 32}
    torch.set_num_threads(config["torch_threads"])
    data = PROJECT_ROOT / "data/processed/swat/normal_v1"
    root = PROJECT_ROOT / "results/swat"
    output = root / "graph_ablation_training_v1"
    if output.exists():
        raise FileExistsError(output)
    preprocessing = json.loads((data / "manifest.json").read_text(encoding="utf-8"))
    schema = build_graph(preprocessing)
    datasets = {name: SwatForecastWindowDataset(data / f"{name}.npz", config["sequence_length"])
                for name in ("train", "validation", "calibration")}
    if not (datasets["train"].timestamps[-1] < datasets["validation"].timestamps[0]
            and datasets["validation"].timestamps[-1] < datasets["calibration"].timestamps[0]):
        raise ValueError("Overlapping Normal splits")
    base = {key: schema[key] for key in ("sensor_columns", "actuator_columns", "nodes")}
    stage = [[a, b] for i, j in schema["edges"] for a, b in ((i, j), (j, i))]
    possible = [[a, b] for a in range(len(base["nodes"])) for b in range(len(base["nodes"])) if a != b]
    random_indices = np.random.default_rng(42).choice(len(possible), size=len(stage), replace=False)
    graphs = {
        "identity": {**base, "arcs": [], "method": "SAGE root path only"},
        "stage": {**base, "arcs": stage, "method": "Bidirectional within-stage cliques"},
        "random": {**base, "arcs": [possible[i] for i in random_indices],
                   "method": "Uniform directed graph matched to stage arc count, fixed RNG seed 42"},
        "dependency": {**base, **dependency_graph(datasets["train"], datasets["validation"])},
    }
    print("Graph arcs:", {name: len(graph["arcs"]) for name, graph in graphs.items()}, flush=True)
    train = DataLoader(Subset(datasets["train"], range(0, len(datasets["train"]), config["window_stride"])),
                       batch_size=config["batch_size"], shuffle=True)
    validation = DataLoader(Subset(datasets["validation"], range(0, len(datasets["validation"]),
                                                               config["validation_stride"])),
                            batch_size=config["batch_size"])
    full = {name: DataLoader(datasets[name], batch_size=config["batch_size"])
            for name in ("validation", "calibration")}
    runs = []
    with TemporaryDirectory(dir=root) as temporary:
        staged = Path(temporary) / "run"
        staged.mkdir()
        (staged / "graph.json").write_text(json.dumps(graphs, indent=2), encoding="utf-8")
        for family in FAMILIES:
            for name in VARIANTS:
                for seed in config["seeds"]:
                    print(f"Training {family}/{name}/{seed}", flush=True)
                    model, report = fit(family, config["width"], seed, graphs[name], config, train,
                                        validation, model_class=GeometricForecast, include_initial=False)
                    validation_errors = channel_errors(model, full["validation"])
                    calibration_errors = channel_errors(model, full["calibration"])
                    path = staged / f"{family}_{name}_seed{seed}.pt"
                    torch.save(model.state_dict(), path)
                    runs.append({"family": family, "graph": name, "seed": seed, **report,
                                 "checkpoint": path.name,
                                 "checkpoint_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                                 "validation": forecast_metrics(validation_errors, model.sensors),
                                 "calibration": calibrate(calibration_errors, validation_errors, config)})
        (staged / "protocol.json").write_text(json.dumps({
            "config": config, "preprocessing": preprocessing, "runs": runs,
            "checkpoint_selection": "Best trained epoch by normal validation; epoch zero excluded",
        }, indent=2, allow_nan=False), encoding="utf-8")
        staged.rename(output)


if __name__ == "__main__":
    main()
