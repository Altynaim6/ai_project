"""Calibrate SWaT forecasting errors on the reserved normal split."""

import hashlib
import json

import numpy as np
import torch
from torch.utils.data import DataLoader

from src.config import PROJECT_ROOT
from src.models.transformer_mixed import MixedForecastTransformer
from src.window_dataset import SwatForecastWindowDataset


@torch.inference_mode()
def score_split(model, path, allow_gaps=False):
    dataset = SwatForecastWindowDataset(path, model.sequence_length, allow_gaps=allow_gaps)
    scores = {"transformer": [], "persistence": []}
    for history, numeric, states in DataLoader(dataset, batch_size=256):
        prediction, logits = model(history)
        last = history[:, -1]
        forecasts = {
            "transformer": (prediction, logits.argmax(dim=-1)),
            "persistence": (last[:, :numeric.shape[1]],
                            last[:, numeric.shape[1]:].reshape_as(logits).argmax(dim=-1)),
        }
        for name, (sensor, actuator) in forecasts.items():
            sensor_error = (sensor - numeric).square().mean(dim=1)
            actuator_error = (actuator != states).float().mean(dim=1)
            scores[name].append((sensor_error + actuator_error).numpy())
    return {name: np.concatenate(batches) for name, batches in scores.items()}


def main():
    torch.set_num_threads(4)
    data = PROJECT_ROOT / "data/processed/swat/normal_v1"
    run = PROJECT_ROOT / "results/swat/transformer_v1_seed42"
    checkpoint_path = run / "checkpoint.pt"
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    training = json.loads((run / "metrics.json").read_text(encoding="utf-8"))
    preprocessing = json.loads((data / "manifest.json").read_text(encoding="utf-8"))
    if training["preprocessing"] != preprocessing:
        raise ValueError("Preprocessing differs from the training run")
    model = MixedForecastTransformer(**checkpoint["config"])
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    calibration = score_split(model, data / "calibration.npz")
    validation = score_split(model, data / "validation.npz")
    result = {
        "score": "sensor_mse + actuator_error_fraction",
        "quantile": 0.99,
        "quantile_method": "linear",
        "alarm_rule": "score > threshold",
        "checkpoint_sha256": hashlib.sha256(checkpoint_path.read_bytes()).hexdigest(),
        "normal_source_sha256": preprocessing["source_sha256"],
        "models": {},
    }
    for name, calibration_scores in calibration.items():
        validation_scores = validation[name]
        if not np.isfinite(calibration_scores).all() or not np.isfinite(validation_scores).all():
            raise ValueError("Nonfinite anomaly scores")
        threshold = float(np.quantile(calibration_scores, 0.99, method="linear"))
        model_result = {"threshold": threshold}
        for split, scores in (("calibration", calibration_scores), ("validation", validation_scores)):
            alarms = int(np.count_nonzero(scores > threshold))
            model_result[split] = {
                "windows": len(scores), "alarms": alarms, "alarm_fraction": alarms / len(scores),
            }
        result["models"][name] = model_result
    serialized = json.dumps(result, indent=2, allow_nan=False)
    with (run / "thresholds.json").open("x", encoding="utf-8") as stream:
        stream.write(serialized + "\n")
    print(serialized)


if __name__ == "__main__":
    main()
