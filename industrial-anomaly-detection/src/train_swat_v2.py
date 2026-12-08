"""Fit and calibrate residual SWaT forecasts using only Normal v1."""

import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, Subset

from src.config import PROJECT_ROOT, load_config
from src.models.transformer_mixed import MixedForecastTransformer
from src.train_swat_graph import SwatGraphForecaster, build_graph
from src.window_dataset import SwatForecastWindowDataset


FAMILIES = ("transformer", "gcn", "hybrid")


class ResidualForecast(nn.Module):
    def __init__(self, family, graph, width, config):
        super().__init__()
        sensors, actuators = len(graph["sensor_columns"]), len(graph["actuator_columns"])
        self.sensors = sensors
        self.sequence_length = config["sequence_length"]
        self.bias = config["categorical_persistence_bias"]
        if family == "transformer":
            self.backbone = MixedForecastTransformer(
                num_numeric=sensors, num_binary=actuators, state_classes=3, one_hot_input=True,
                sequence_length=self.sequence_length, d_model=width, num_layers=config["num_layers"],
            )
        else:
            self.backbone = SwatGraphForecaster(
                graph, family == "hybrid", d_model=width, num_layers=config["num_layers"],
                sequence_length=self.sequence_length,
            )
        for head in (self.backbone.numeric_head, self.backbone.binary_head):
            nn.init.zeros_(head.weight)
            nn.init.zeros_(head.bias)

    def forward(self, history):
        numeric, logits = self.backbone(history)
        last = history[:, -1]
        return last[:, :self.sensors] + numeric, logits + self.bias * last[:, self.sensors:].reshape_as(logits)


def channel_errors(model, loader):
    if model is not None:
        model.eval()
    batches = []
    with torch.inference_mode():
        for history, numeric, states in loader:
            if model is None:
                last = history[:, -1]
                predictions = last[:, :numeric.shape[1]]
                categories = last[:, numeric.shape[1]:].unflatten(-1, (-1, 3)).argmax(-1)
            else:
                predictions, logits = model(history)
                categories = logits.argmax(-1)
            batches.append(torch.cat([(predictions - numeric).square(),
                                      (categories != states).float()], dim=1).numpy())
    return np.concatenate(batches)


def forecast_metrics(errors, sensors):
    return {"sensor_mse": float(errors[:, :sensors].mean(dtype=np.float64)),
            "actuator_error": float(errors[:, sensors:].mean(dtype=np.float64))}


def aggregate(errors, mean, scale, mode, k):
    standardized = (errors - mean) / scale
    if mode == "top_k":
        standardized = np.partition(standardized, -k, axis=1)[:, -k:]
    return standardized.mean(axis=1)


def calibrate(calibration, validation, config):
    mean = calibration.mean(axis=0, dtype=np.float64)
    scale = np.maximum(calibration.std(axis=0, dtype=np.float64), config["scale_floor"])
    outcomes = {}
    for mode in ("mean", "top_k"):
        scores = aggregate(calibration, mean, scale, mode, config["top_k"])
        threshold = float(np.quantile(scores, config["quantile"]))
        val_scores = aggregate(validation, mean, scale, mode, config["top_k"])
        outcomes[mode] = {"threshold": threshold, "calibration_fpr": float((scores > threshold).mean()),
                          "validation_fpr": float((val_scores > threshold).mean())}
    mode = min(outcomes, key=lambda name: abs(outcomes[name]["validation_fpr"] - (1 - config["quantile"])))
    return {"aggregation": mode, "mean": mean.tolist(), "scale": scale.tolist(),
            "candidates": outcomes, **outcomes[mode]}


def fit(family, width, seed, graph, config, train, validation,
        model_class=ResidualForecast, include_initial=True):
    torch.manual_seed(seed)
    model = model_class(family, graph, width, config)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config["learning_rate"])
    sensors = model.sensors
    initial = forecast_metrics(channel_errors(model, validation), sensors)
    history = [{"epoch": 0, **initial}]
    best = {key: value.clone() for key, value in model.state_dict().items()}
    best_score, best_epoch = sum(initial.values()), 0
    if not include_initial:
        best_score = float("inf")
    for epoch in range(1, config["max_epochs"] + 1):
        model.train()
        for history_tensor, numeric, states in train:
            optimizer.zero_grad()
            predicted, logits = model(history_tensor)
            loss = F.mse_loss(predicted, numeric) + F.cross_entropy(logits.transpose(1, 2), states)
            loss.backward()
            optimizer.step()
        values = forecast_metrics(channel_errors(model, validation), sensors)
        history.append({"epoch": epoch, **values})
        score = sum(values.values())
        if score < best_score:
            best_score, best_epoch = score, epoch
            best = {key: value.clone() for key, value in model.state_dict().items()}
        if epoch - best_epoch >= config["early_stopping_patience"]:
            break
    model.load_state_dict(best)
    print(family, width, seed, "best epoch", best_epoch, "validation", best_score, flush=True)
    return model, {"width": width, "best_epoch": best_epoch, "selection_score": best_score,
                   "stopping_reason": ("patience" if epoch - best_epoch >= config["early_stopping_patience"]
                                       else "epoch_limit"), "history": history}


def main():
    config = load_config()["swat_v2"]
    torch.set_num_threads(config["torch_threads"])
    data = PROJECT_ROOT / "data/processed/swat/normal_v1"
    root = PROJECT_ROOT / "results/swat"
    output = root / "training_v2"
    if output.exists():
        raise FileExistsError(output)
    preprocessing = json.loads((data / "manifest.json").read_text(encoding="utf-8"))
    graph = build_graph(preprocessing)
    sensors = len(graph["sensor_columns"])
    datasets = {name: SwatForecastWindowDataset(data / f"{name}.npz", config["sequence_length"])
                for name in ("train", "validation", "calibration")}
    if not (datasets["train"].timestamps[-1] < datasets["validation"].timestamps[0]
            and datasets["validation"].timestamps[-1] < datasets["calibration"].timestamps[0]):
        raise ValueError("Normal split timestamps overlap or are out of order")
    loaders = {name: DataLoader(dataset, batch_size=config["batch_size"])
               for name, dataset in datasets.items()}
    train = DataLoader(Subset(datasets["train"], range(0, len(datasets["train"]), config["window_stride"])),
                       batch_size=config["batch_size"], shuffle=True)
    validation = DataLoader(Subset(datasets["validation"],
                                   range(0, len(datasets["validation"]), config["validation_stride"])),
                            batch_size=config["batch_size"])
    runs = []
    trials = {}
    with TemporaryDirectory(dir=root) as temporary:
        staged = Path(temporary) / "training"
        staged.mkdir()
        for family in FAMILIES:
            first, *remaining = config["seeds"]
            candidates = [fit(family, width, first, graph, config, train, validation)
                          for width in config["d_models"]]
            trials[family] = [report for _, report in candidates]
            chosen, report = min(candidates, key=lambda item: item[1]["selection_score"])
            width = report["width"]
            seed_runs = [(first, chosen, report)]
            for seed in remaining:
                model, report = fit(family, width, seed, graph, config, train, validation)
                seed_runs.append((seed, model, report))
            for seed, model, report in seed_runs:
                calibration = channel_errors(model, loaders["calibration"])
                validation_errors = channel_errors(model, loaders["validation"])
                filename = f"{family}_seed{seed}.pt"
                path = staged / filename
                torch.save(model.state_dict(), path)
                runs.append({"family": family, "seed": seed, **report, "checkpoint": filename,
                             "checkpoint_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                             "validation": forecast_metrics(validation_errors, sensors),
                             "calibration": calibrate(calibration, validation_errors, config)})
        persistence_validation = channel_errors(None, loaders["validation"])
        persistence_calibration = channel_errors(None, loaders["calibration"])
        runs.append({"family": "persistence", "seed": None,
                     "validation": forecast_metrics(persistence_validation, sensors),
                     "calibration": calibrate(persistence_calibration, persistence_validation, config)})
        summary = {"config": config, "preprocessing": preprocessing, "graph": graph,
                   "width_trials": trials, "runs": runs}
        (staged / "protocol.json").write_text(json.dumps(summary, indent=2, allow_nan=False), encoding="utf-8")
        staged.rename(output)


if __name__ == "__main__":
    main()
