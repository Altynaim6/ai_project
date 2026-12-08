"""Evaluate frozen SWaT v2 models on the existing Attack v0 recording."""

import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from src.analyze_swat_results import LONG_EPISODE, operating_metrics, temporal_tables
from src.config import PROJECT_ROOT
from src.evaluate_swat import read_attack
from src.train_swat_v2 import ResidualForecast, aggregate, channel_errors
from src.window_dataset import SwatForecastWindowDataset


def mean_contributions(errors, mean, scale, mode, k):
    standardized = (errors - mean) / scale
    if mode == "mean":
        return standardized.mean(axis=0) / standardized.shape[1]
    selected = np.argpartition(standardized, -k, axis=1)[:, -k:]
    values = np.take_along_axis(standardized, selected, axis=1)
    return np.bincount(selected.ravel(), weights=values.ravel(),
                       minlength=standardized.shape[1]) / (len(errors) * k)


def main():
    root = PROJECT_ROOT / "results/swat"
    output = root / "evaluation_v2"
    if output.exists():
        raise FileExistsError(output)
    training = root / "training_v2"
    protocol_path = training / "protocol.json"
    protocol = json.loads(protocol_path.read_text(encoding="utf-8"))
    config = protocol["config"]
    torch.set_num_threads(config["torch_threads"])
    source = PROJECT_ROOT / "data/raw/swat/SWaT_Dataset_Attack_v0.xlsx"
    print("Reading Attack v0 with the frozen v2 protocol", flush=True)
    raw_times, raw_labels, numeric, categorical = read_attack(source, protocol["preprocessing"])
    positive = np.flatnonzero(raw_labels)
    cuts = np.flatnonzero((np.diff(positive) != 1)
                         | (np.diff(raw_times[positive]) != np.timedelta64(1, "s"))) + 1
    episodes = [(raw_times[part[0]], raw_times[part[-1]])
                for part in np.split(positive, cuts) if len(part)]
    long_episode = tuple(map(np.datetime64, LONG_EPISODE))
    if long_episode not in episodes:
        raise ValueError("Missing reference long episode")
    rows, episode_rows, channel_rows = [], [], []
    with TemporaryDirectory(dir=root) as temporary:
        staged = Path(temporary) / "evaluation"
        staged.mkdir()
        arrays = Path(temporary) / "attack.npz"
        np.savez(arrays, timestamps=raw_times, numeric=numeric, categorical=categorical)
        dataset = SwatForecastWindowDataset(arrays, config["sequence_length"], allow_gaps=True)
        loader = DataLoader(dataset, batch_size=config["batch_size"])
        calibration_loader = DataLoader(SwatForecastWindowDataset(
            PROJECT_ROOT / "data/processed/swat/normal_v1/calibration.npz", config["sequence_length"]
        ), batch_size=config["batch_size"])
        targets = dataset.starts + dataset.sequence_length
        times, labels = raw_times[targets], raw_labels[targets]
        reference = pd.read_csv(root / "graph_v1_seed42/attack_v0_comparison/predictions.csv",
                                parse_dates=["timestamp"], usecols=["timestamp", "attack"])
        np.testing.assert_array_equal(times, reference.timestamp.to_numpy(dtype="datetime64[s]"))
        np.testing.assert_array_equal(labels, reference.attack)
        retained = (times < long_episode[0]) | (times > long_episode[1])
        predictions = pd.DataFrame({"timestamp": times, "attack": labels})
        persistence_errors = channel_errors(None, loader)
        persistence_calibration = channel_errors(None, calibration_loader)
        for run in protocol["runs"]:
            family, seed = run["family"], run["seed"]
            name = family if seed is None else f"{family}_seed{seed}"
            model = None
            if seed is not None:
                checkpoint = training / run["checkpoint"]
                if hashlib.sha256(checkpoint.read_bytes()).hexdigest() != run["checkpoint_sha256"]:
                    raise ValueError(f"Checkpoint digest differs for {name}")
                model = ResidualForecast(family, protocol["graph"], run["width"], config)
                model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
                if run["best_epoch"] == 0:
                    residual_heads = (model.backbone.numeric_head, model.backbone.binary_head)
                    if model.bias <= 0 or any(torch.count_nonzero(parameter).item()
                                              for head in residual_heads for parameter in head.parameters()):
                        raise ValueError(f"Epoch-zero checkpoint is not persistence for {name}")
                    model = None
            errors = persistence_errors if model is None else channel_errors(model, loader)
            calibration = run["calibration"]
            mean, scale = np.array(calibration["mean"]), np.array(calibration["scale"])
            scores = aggregate(errors, mean, scale, calibration["aggregation"], config["top_k"])
            alarms = scores > calibration["threshold"]
            predictions[f"{name}_score"] = scores
            predictions[f"{name}_alarm"] = alarms
            for scope, mask, selected_episodes in (
                ("all", np.ones(len(times), dtype=bool), episodes),
                ("without_long_episode", retained, [pair for pair in episodes if pair != long_episode]),
            ):
                values = operating_metrics(labels[mask], scores[mask], alarms[mask], times[mask], selected_episodes)
                rows.append(dict(model=family, seed=seed, scope=scope, **values))
                if scope == "all":
                    print(name, {key: values[key] for key in ("f1", "false_positive_rate", "auroc")}, flush=True)
            for start, end in episodes:
                inside = (times >= start) & (times <= end)
                episode_rows.append(dict(model=name, start=str(start), end=str(end),
                                         seconds=int(inside.sum()), recall=float(alarms[inside].mean())))
            names = protocol["graph"]["sensor_columns"] + protocol["graph"]["actuator_columns"]
            test_mean = errors[~labels].mean(axis=0, dtype=np.float64)
            mode, k = calibration["aggregation"], config["top_k"]
            calibration_errors = (persistence_calibration if model is None
                                  else channel_errors(model, calibration_loader))
            calibration_contribution = mean_contributions(calibration_errors, mean, scale, mode, k)
            test_contribution = mean_contributions(errors[~labels], mean, scale, mode, k)
            for channel, center, spread, test, normal_term, test_term in zip(
                names, mean, scale, test_mean, calibration_contribution, test_contribution
            ):
                channel_rows.append(dict(model=name, channel=channel, calibration_mean_error=center,
                                         calibration_scale=spread, test_normal_mean_error=test,
                                         mean_standardized_shift=(test - center) / spread,
                                         calibration_score_contribution=normal_term,
                                         test_normal_score_contribution=test_term))
        metrics = pd.DataFrame(rows)
        metrics.to_csv(staged / "per_seed.csv", index=False)
        grouped = metrics.groupby(["model", "scope"])[
            ["auroc", "auprc_average_precision", "f1", "false_positive_rate", "recall",
             "episodes_detected", "youden", "precision_lift", "expected_random_detected_episodes"]
        ].agg(["mean", "std", "count"])
        grouped.columns = ["_".join(pair) for pair in grouped.columns]
        grouped.to_csv(staged / "summary.csv")
        pd.DataFrame(episode_rows).to_csv(staged / "episode_recall.csv", index=False)
        pd.DataFrame(channel_rows).to_csv(staged / "channel_errors.csv", index=False)
        predictions.to_csv(staged / "predictions.csv", index=False)
        baselines = {}
        for scope, prevalence in (("all", float(labels.mean())),
                                  ("without_long_episode", float(labels[retained].mean()))):
            baselines[scope] = {"prevalence": prevalence, "always_alarm_f1": 2 * prevalence / (1 + prevalence),
                                "random_auroc": 0.5, "random_auprc": prevalence,
                                "random_f1_at_half_alarm_rate": prevalence / (prevalence + 0.5)}
        (staged / "provenance.json").write_text(json.dumps({
            "training_protocol_sha256": hashlib.sha256(protocol_path.read_bytes()).hexdigest(),
            "source": source.name, "scored_seconds": len(times), "episodes": len(episodes),
            "baselines": baselines,
            "interpretation": "Retrospective evaluation on the previously examined Attack v0 recording",
        }, indent=2), encoding="utf-8")
        for seed in config["seeds"]:
            destination = staged / f"seed{seed}"
            destination.mkdir()
            temporal_tables(predictions.rename(columns={
                f"{family}_seed{seed}_alarm": f"{family}_alarm"
                for family in ("transformer", "gcn", "hybrid")
            }), episodes, destination)
        staged.rename(output)


if __name__ == "__main__":
    main()
