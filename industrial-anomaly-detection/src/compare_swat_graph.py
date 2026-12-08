"""Compare four frozen SWaT forecasters on the same Attack v0 windows."""

import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
import torch

from src.calibrate_swat import score_split
from src.config import PROJECT_ROOT
from src.evaluate_swat import metrics, read_attack
from src.train_swat_graph import SwatGraphForecaster
from src.window_dataset import SwatForecastWindowDataset


def main():
    torch.set_num_threads(4)
    root = PROJECT_ROOT / "results/swat"
    baseline = root / "transformer_v1_seed42/attack_v0_evaluation"
    run = root / "graph_v1_seed42"
    output = run / "attack_v0_comparison"
    if output.exists():
        raise FileExistsError(output)
    previous = json.loads((baseline / "metrics.json").read_text(encoding="utf-8"))
    predictions = pd.read_csv(baseline / "predictions.csv", parse_dates=["timestamp"])
    training = json.loads((run / "metrics.json").read_text(encoding="utf-8"))
    preprocessing = training["preprocessing"]
    if preprocessing["source_sha256"] != previous["threshold_protocol"]["normal_source_sha256"]:
        raise ValueError("Normal data provenance differs across experiments")

    source = PROJECT_ROOT / "data/raw/swat/SWaT_Dataset_Attack_v0.xlsx"
    print("Reading Attack v0", flush=True)
    times, labels, numeric, categorical = read_attack(source, preprocessing)
    positive = np.flatnonzero(labels)
    cuts = np.flatnonzero((np.diff(positive) != 1)
                         | (np.diff(times[positive]) != np.timedelta64(1, "s"))) + 1
    episodes = [(times[group[0]], times[group[-1]]) for group in np.split(positive, cuts) if len(group)]
    results = {}
    for name in ("persistence", "transformer"):
        results[name] = metrics(predictions.attack.to_numpy(), predictions[f"{name}_alarm"].to_numpy(),
                                predictions.timestamp.to_numpy(dtype="datetime64[s]"), episodes)
        if results[name] != previous["models"][name]:
            raise ValueError(f"Earlier evaluation differs for {name}")
    with TemporaryDirectory(dir=run) as temporary:
        arrays = Path(temporary) / "attack.npz"
        np.savez(arrays, numeric=numeric, categorical=categorical, timestamps=times)
        for name in ("gcn", "hybrid"):
            path = run / f"{name}.pt"
            protocol = training[name]
            if (hashlib.sha256(path.read_bytes()).hexdigest() != protocol["checkpoint_sha256"]
                    or protocol["anomaly_score"] != "sensor_mse + actuator_error_fraction"
                    or protocol["alarm_rule"] != "score > threshold"):
                raise ValueError(f"Frozen protocol mismatch for {name}")
            checkpoint = torch.load(path, map_location="cpu", weights_only=True)
            model = SwatGraphForecaster(**checkpoint["config"]).eval()
            model.load_state_dict(checkpoint["state_dict"])
            dataset = SwatForecastWindowDataset(arrays, model.sequence_length, allow_gaps=True)
            indices = dataset.starts + model.sequence_length
            np.testing.assert_array_equal(times[indices], predictions.timestamp.to_numpy(dtype="datetime64[s]"))
            np.testing.assert_array_equal(labels[indices], predictions.attack.to_numpy())
            scores = score_split(model, arrays, allow_gaps=True)["transformer"]
            if not np.isfinite(scores).all():
                raise ValueError(f"Nonfinite scores for {name}")
            alarms = scores > protocol["threshold"]
            predictions[f"{name}_score"] = scores
            predictions[f"{name}_alarm"] = alarms
            results[name] = metrics(labels[indices], alarms, times[indices], episodes)
            print(f"Scored {name}", flush=True)
        staged = Path(temporary) / "comparison"
        staged.mkdir()
        table = pd.DataFrame([
            {"model": name, **{key: value for key, value in result.items() if key != "episodes"}}
            for name, result in results.items()
        ])
        table.to_csv(staged / "comparison.csv", index=False)
        predictions.to_csv(staged / "predictions.csv", index=False)
        (staged / "metrics.json").write_text(json.dumps(results, indent=2, allow_nan=False), encoding="utf-8")
        staged.rename(output)
    print(table.to_string(index=False))


if __name__ == "__main__":
    main()
