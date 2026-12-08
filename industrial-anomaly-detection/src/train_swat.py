"""Train a SWaT forecaster and compare it with persistence on validation."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader, Subset

from src.config import PROJECT_ROOT
from src.models.transformer_mixed import MixedForecastTransformer
from src.window_dataset import SwatForecastWindowDataset


def validate(model, loader):
    model.eval()
    totals = torch.zeros(4, dtype=torch.float64)
    with torch.inference_mode():
        for history, numeric, states in loader:
            predicted, logits = model(history)
            last = history[:, -1]
            last_states = last[:, numeric.shape[1]:].reshape_as(logits).argmax(dim=-1)
            totals += torch.stack([
                (predicted - numeric).square().mean(dim=1).sum(),
                (logits.argmax(dim=-1) != states).float().mean(dim=1).sum(),
                (last[:, :numeric.shape[1]] - numeric).square().mean(dim=1).sum(),
                (last_states != states).float().mean(dim=1).sum(),
            ]).double()
    model_mse, model_error, baseline_mse, baseline_error = (totals / len(loader.dataset)).tolist()
    return {
        "transformer": {"sensor_mse": model_mse, "actuator_error": model_error},
        "persistence": {"sensor_mse": baseline_mse, "actuator_error": baseline_error},
    }


def main():
    data = PROJECT_ROOT / "data/processed/swat/normal_v1"
    output = PROJECT_ROOT / "results/swat/transformer_v1_seed42"
    if output.exists():
        raise FileExistsError(output)
    seed, epochs, stride, batch_size = 42, 3, 5, 256
    torch.manual_seed(seed)
    torch.set_num_threads(4)
    train = SwatForecastWindowDataset(data / "train.npz")
    validation = SwatForecastWindowDataset(data / "validation.npz")
    train_subset = Subset(train, range(0, len(train), stride))
    train_loader = DataLoader(train_subset, batch_size=batch_size, shuffle=True)
    validation_loader = DataLoader(validation, batch_size=batch_size)
    model = MixedForecastTransformer(
        num_numeric=train.numeric.shape[1], num_binary=train.categorical.shape[1],
        state_classes=3, one_hot_input=True, d_model=16, num_layers=1,
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001)
    output.parent.mkdir(parents=True, exist_ok=True)
    history, best_score = [], float("inf")
    with TemporaryDirectory(dir=output.parent) as temporary:
        staged = Path(temporary) / "run"
        staged.mkdir()
        for epoch in range(1, epochs + 1):
            model.train()
            for inputs, numeric, states in train_loader:
                optimizer.zero_grad()
                predicted, logits = model(inputs)
                loss = F.mse_loss(predicted, numeric) + F.cross_entropy(logits.transpose(1, 2), states)
                loss.backward()
                optimizer.step()
            metrics = validate(model, validation_loader)
            history.append({"epoch": epoch, **metrics})
            print(json.dumps(history[-1], allow_nan=False), flush=True)
            score = sum(metrics["transformer"].values())
            if score < best_score:
                best_score, best_epoch = score, epoch
                torch.save({"config": model.model_config, "state_dict": model.state_dict()},
                           staged / "checkpoint.pt")
        summary = {
            "seed": seed, "batch_size": batch_size, "learning_rate": 0.001,
            "train_stride": stride, "train_windows_per_epoch": len(train_subset),
            "validation_windows": len(validation), "best_epoch": best_epoch,
            "selection_metric": "sensor_mse + actuator_error", "epochs": history,
            "preprocessing": json.loads((data / "manifest.json").read_text(encoding="utf-8")),
        }
        (staged / "metrics.json").write_text(json.dumps(summary, indent=2, allow_nan=False),
                                             encoding="utf-8")
        staged.rename(output)


if __name__ == "__main__":
    main()
