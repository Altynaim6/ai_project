"""Describe when frozen Transformer false alarms occur and their score composition."""

import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Subset

from src.evaluate_swat import read_attack
from src.config import PROJECT_ROOT
from src.models.transformer_mixed import MixedForecastTransformer
from src.window_dataset import SwatForecastWindowDataset


def main():
    torch.set_num_threads(4)
    run = PROJECT_ROOT / "results/swat/transformer_v1_seed42"
    evaluation = run / "attack_v0_evaluation"
    predictions = pd.read_csv(evaluation / "predictions.csv", parse_dates=["timestamp"])
    thresholds = json.loads((run / "thresholds.json").read_text(encoding="utf-8"))
    preprocessing = json.loads((run / "metrics.json").read_text(encoding="utf-8"))["preprocessing"]
    threshold = thresholds["models"]["transformer"]["threshold"]
    normal = ~predictions["attack"]
    false_alarm = normal & (predictions["transformer_score"] > threshold)
    if not np.array_equal(predictions["transformer_alarm"], predictions["transformer_score"] > threshold):
        raise ValueError("Saved alarms differ from frozen threshold")
    timeline = predictions.assign(normal=normal, false_alarm=false_alarm).set_index("timestamp")
    hourly = timeline[["normal", "false_alarm", "attack"]].resample("h").sum()
    hourly["false_alarm_rate"] = hourly["false_alarm"] / hourly["normal"]
    daily = hourly[["normal", "false_alarm", "attack"]].resample("D").sum()
    daily["false_alarm_rate"] = daily["false_alarm"] / daily["normal"]
    first_attack = predictions.loc[~normal, "timestamp"].min()
    before = predictions["timestamp"] < first_attack
    print(daily.to_string(), flush=True)
    print("first attack", first_attack, "first false alarm", predictions.loc[false_alarm, "timestamp"].min(),
          "before attack", int((before & false_alarm).sum()), int((before & normal).sum()), flush=True)

    path = run / "checkpoint.pt"
    if hashlib.sha256(path.read_bytes()).hexdigest() != thresholds["checkpoint_sha256"]:
        raise ValueError("Checkpoint differs from frozen threshold")
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    model = MixedForecastTransformer(**checkpoint["config"])
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    source = PROJECT_ROOT / "data/raw/swat/SWaT_Dataset_Attack_v0.xlsx"
    times, labels, numeric, states = read_attack(source, preprocessing)
    with TemporaryDirectory(dir=run) as temporary:
        arrays = Path(temporary) / "test.npz"
        np.savez(arrays, numeric=numeric, categorical=states, timestamps=times)
        dataset = SwatForecastWindowDataset(arrays, model.sequence_length, allow_gaps=True)
        indices = dataset.starts + model.sequence_length
        if not (np.array_equal(times[indices], predictions["timestamp"].to_numpy(dtype="datetime64[s]"))
                and np.array_equal(labels[indices], predictions["attack"])):
            raise ValueError("Workbook rows differ from saved evaluation")
        sensors, actuators = preprocessing["sensor_columns"], preprocessing["actuator_columns"]
        sensor_sum, actuator_sum = np.zeros(len(sensors)), np.zeros(len(actuators))
        channel_sufficient = np.zeros(len(sensors) + len(actuators), dtype=np.int64)
        sensor_only = actuator_only = 0
        saved_scores = predictions.loc[false_alarm, "transformer_score"].to_numpy()
        offset = 0
        subset = Subset(dataset, np.flatnonzero(false_alarm).tolist())
        with torch.inference_mode():
            for history, numeric_target, state_target in DataLoader(subset, batch_size=256):
                forecast, logits = model(history)
                sensor_error = (forecast - numeric_target).square()
                actuator_error = (logits.argmax(dim=-1) != state_target).float()
                sensor_score = sensor_error.mean(dim=1)
                actuator_score = actuator_error.mean(dim=1)
                score = (sensor_score + actuator_score).numpy()
                np.testing.assert_allclose(score, saved_scores[offset:offset + len(score)], rtol=1e-5, atol=1e-6)
                offset += len(score)
                sensor_sum += sensor_error.sum(dim=0, dtype=torch.float64).numpy() / len(sensors)
                actuator_sum += actuator_error.sum(dim=0, dtype=torch.float64).numpy() / len(actuators)
                sensor_only += int((sensor_score > threshold).sum())
                actuator_only += int((actuator_score > threshold).sum())
                contributions = torch.cat([sensor_error / len(sensors), actuator_error / len(actuators)], dim=1)
                channel_sufficient += (contributions > threshold).sum(dim=0).numpy()
        totals = np.r_[sensor_sum, actuator_sum]
        channels = pd.DataFrame({
            "channel": sensors + actuators, "type": ["sensor"] * len(sensors) + ["actuator"] * len(actuators),
            "mean_score_contribution": totals / offset, "share_of_total_score": totals / totals.sum(),
            "seconds_channel_alone_exceeds_threshold": channel_sufficient,
        }).sort_values("mean_score_contribution", ascending=False)
        output = evaluation / "false_alarm_diagnostics"
        output.mkdir(exist_ok=True)
        hourly.to_csv(output / "hourly.csv")
        daily.to_csv(output / "daily.csv")
        channels.to_csv(output / "channels.csv", index=False)
        figure, axis = plt.subplots(figsize=(12, 4), layout="constrained")
        axis.step(hourly.index, hourly["false_alarm_rate"] * 100, where="post")
        axis.axvline(first_attack, color="tab:red", linestyle="--", label="First attack label")
        axis.set(ylabel="False alarms (% of normal seconds)", xlabel="Workbook time", ylim=(0, 102))
        axis.legend()
        figure.savefig(output / "hourly.png", dpi=150)
        plt.close(figure)
        print(channels.head(12).to_string(index=False))
        print("sensor share", sensor_sum.sum() / totals.sum(), "component-only counts", sensor_only, actuator_only)


if __name__ == "__main__":
    main()
