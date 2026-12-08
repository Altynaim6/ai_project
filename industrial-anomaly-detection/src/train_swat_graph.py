"""Train and calibrate graph forecasters on SWaT Normal v1."""

import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, Subset

from src.calibrate_swat import score_split
from src.config import PROJECT_ROOT
from src.models.transformer_mixed import MixedForecastTransformer
from src.train_swat import validate
from src.window_dataset import SwatForecastWindowDataset


def build_graph(preprocessing):
    sensors = preprocessing["sensor_columns"]
    actuators = preprocessing["actuator_columns"]
    nodes = sensors + actuators
    stages = [int(name[-3]) for name in nodes]
    if len(set(nodes)) != len(nodes) or set(stages) != set(range(1, 7)):
        raise ValueError("Expected unique SWaT tags from stages 1 through 6")
    edges = [[i, j] for i, stage in enumerate(stages)
             for j in range(i + 1, len(nodes)) if stage == stages[j]]
    return {
        "construction": "Undirected same-stage grouping by tag's hundreds digit",
        "interpretation": "Stage-level structural prior. Edges do not describe verified piping or control dependencies.",
        "sensor_columns": sensors, "actuator_columns": actuators,
        "nodes": [{"tag": name, "stage": stage} for name, stage in zip(nodes, stages)],
        "edges": edges,
    }


class SwatGraphForecaster(MixedForecastTransformer):
    def __init__(self, graph, temporal, d_model=16, num_layers=1, sequence_length=30):
        sensors = len(graph["sensor_columns"])
        actuators = len(graph["actuator_columns"])
        super().__init__(num_numeric=sensors, num_binary=actuators, state_classes=3,
                         one_hot_input=True, d_model=d_model, num_layers=num_layers,
                         sequence_length=sequence_length)
        self.model_config = {"graph": graph, "temporal": temporal}
        self.sensors = sensors
        self.temporal = temporal
        size = sensors + actuators
        adjacency = torch.eye(size)
        for first, second in graph["edges"]:
            adjacency[first, second] = adjacency[second, first] = 1
        inverse = adjacency.sum(dim=1).rsqrt()
        self.register_buffer("adjacency", inverse[:, None] * adjacency * inverse[None, :])
        self.node_projection = nn.Linear(4, 4)
        self.graph_projection = nn.Linear(8, 4)
        self.input_projection = nn.Linear(size * 4, d_model)
        if not temporal:
            del self.encoder

    def encode(self, history):
        history = history if self.temporal else history[:, -1:]
        sensors = F.pad(history[..., :self.sensors].unsqueeze(-1), (0, 3))
        states = history[..., self.sensors:].unflatten(-1, (self.num_binary, 3))
        states = F.pad(states, (1, 0))
        local = self.node_projection(torch.cat([sensors, states], dim=-2)).relu()
        neighbors = self.adjacency @ local
        spatial = self.graph_projection(torch.cat([local, neighbors], dim=-1)).relu()
        tokens = self.input_projection(spatial.flatten(-2))
        if not self.temporal:
            return tokens
        length = tokens.shape[1]
        mask = torch.ones(length, length, dtype=torch.bool, device=tokens.device).triu(1)
        return self.encoder(tokens + self.positional_encoding[:, :length], mask=mask)


def train_and_calibrate(graph, temporal, data, output):
    seed, epochs, stride, batch_size = 42, 3, 5, 256
    torch.manual_seed(seed)
    name = "hybrid" if temporal else "gcn"
    train = SwatForecastWindowDataset(data / "train.npz")
    validation = SwatForecastWindowDataset(data / "validation.npz")
    subset = Subset(train, range(0, len(train), stride))
    train_loader = DataLoader(subset, batch_size=batch_size, shuffle=True)
    validation_loader = DataLoader(validation, batch_size=batch_size)
    model = SwatGraphForecaster(graph, temporal)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001)
    history, best_score = [], float("inf")
    checkpoint_path = output / f"{name}.pt"
    for epoch in range(1, epochs + 1):
        model.train()
        for inputs, numeric, states in train_loader:
            optimizer.zero_grad()
            predicted, logits = model(inputs)
            loss = F.mse_loss(predicted, numeric) + F.cross_entropy(logits.transpose(1, 2), states)
            loss.backward()
            optimizer.step()
        metrics = validate(model, validation_loader)["transformer"]
        history.append({"epoch": epoch, **metrics})
        print(name, history[-1], flush=True)
        score = sum(metrics.values())
        if score < best_score:
            best_score, best_epoch = score, epoch
            torch.save({"config": model.model_config, "state_dict": model.state_dict()}, checkpoint_path)

    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    model = SwatGraphForecaster(**checkpoint["config"])
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    normal_scores = {
        split: score_split(model, data / f"{split}.npz")["transformer"]
        for split in ("calibration", "validation")
    }
    threshold = float(np.quantile(normal_scores["calibration"], 0.99, method="linear"))
    summary = {
        "seed": seed, "batch_size": batch_size, "train_stride": stride,
        "learning_rate": 0.001, "train_windows_per_epoch": len(subset),
        "epochs": history, "best_epoch": best_epoch,
        "selection_metric": "sensor_mse + actuator_error",
        "anomaly_score": "sensor_mse + actuator_error_fraction",
        "quantile": 0.99, "quantile_method": "linear", "threshold": threshold,
        "alarm_rule": "score > threshold",
        "checkpoint_sha256": hashlib.sha256(checkpoint_path.read_bytes()).hexdigest(),
    }
    for split, scores in normal_scores.items():
        alarms = int(np.count_nonzero(scores > threshold))
        summary[split] = {"windows": len(scores), "alarms": alarms, "alarm_fraction": alarms / len(scores)}
    print(name, "threshold", threshold, "validation", summary["validation"], flush=True)
    return summary


def main():
    torch.set_num_threads(4)
    data = PROJECT_ROOT / "data/processed/swat/normal_v1"
    output = PROJECT_ROOT / "results/swat/graph_v1_seed42"
    if output.exists():
        raise FileExistsError(output)
    preprocessing = json.loads((data / "manifest.json").read_text(encoding="utf-8"))
    graph = build_graph(preprocessing)
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as temporary:
        staged = Path(temporary) / "run"
        staged.mkdir()
        (staged / "graph.json").write_text(json.dumps(graph, indent=2), encoding="utf-8")
        summary = {"preprocessing": preprocessing}
        for name, temporal in (("gcn", False), ("hybrid", True)):
            summary[name] = train_and_calibrate(graph, temporal, data, staged)
        (staged / "metrics.json").write_text(json.dumps(summary, indent=2, allow_nan=False),
                                             encoding="utf-8")
        staged.rename(output)


if __name__ == "__main__":
    main()
