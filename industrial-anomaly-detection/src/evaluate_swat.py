"""Evaluate the two frozen SWaT forecasters on the Attack v0 workbook."""

import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from openpyxl import load_workbook
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support

from src.calibrate_swat import score_split
from src.config import PROJECT_ROOT
from src.models.transformer_mixed import MixedForecastTransformer
from src.window_dataset import SwatForecastWindowDataset


def read_attack(path, preprocessing, max_rows=None):
    workbook = load_workbook(path, read_only=True, data_only=True)
    try:
        max_row = None if max_rows is None else max_rows + 2
        rows = workbook["Combined Data"].iter_rows(min_row=2, max_row=max_row, values_only=True)
        header = [str(value).strip() for value in next(rows)]
        sensors = preprocessing["sensor_columns"]
        actuators = preprocessing["actuator_columns"]
        if len(header) != len(set(header)) or set(header) != set(
            ["Timestamp", "Normal/Attack", *sensors, *actuators]
        ):
            raise ValueError("Attack workbook schema differs from the training schema")
        frame = pd.DataFrame.from_records(rows, columns=header)
    finally:
        workbook.close()
    timestamps = pd.to_datetime(
        frame["Timestamp"].str.strip(), format="%d/%m/%Y %I:%M:%S %p", errors="raise"
    ).to_numpy(dtype="datetime64[s]")
    labels = frame["Normal/Attack"].str.replace(r"\s+", "", regex=True).str.casefold()
    if not labels.isin(["normal", "attack"]).all():
        raise ValueError(f"Unexpected labels: {labels.value_counts(dropna=False).to_dict()}")
    numeric = (frame[sensors].to_numpy(dtype=np.float64) - preprocessing["sensor_mean_train"])
    numeric /= preprocessing["sensor_scale_train"]
    categorical = frame[actuators].to_numpy(dtype=np.float64)
    if not np.isin(categorical, [0, 1, 2]).all() or not np.isfinite(numeric).all():
        raise ValueError("Unexpected test feature values")
    return timestamps, labels.eq("attack").to_numpy(), numeric.astype(np.float32), categorical.astype(np.uint8)


def metrics(labels, alarms, timestamps, episodes):
    tn, fp, fn, tp = confusion_matrix(labels, alarms, labels=[False, True]).ravel()
    precision, recall, f1, _ = precision_recall_fscore_support(
        labels, alarms, average="binary", zero_division=0
    )
    alarm_times = timestamps[alarms]
    entries = []
    for start, end in episodes:
        index = np.searchsorted(alarm_times, start)
        detected = index < len(alarm_times) and alarm_times[index] <= end
        entries.append({
            "start": str(start), "end": str(end),
            "delay_seconds": int((alarm_times[index] - start) / np.timedelta64(1, "s")) if detected else None,
        })
    delays = [item["delay_seconds"] for item in entries if item["delay_seconds"] is not None]
    return {
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
        "precision": float(precision), "recall": float(recall), "f1": float(f1),
        "false_positive_rate": float(fp / (fp + tn)),
        "episodes_detected": len(delays), "episodes_total": len(entries),
        "median_delay_seconds": float(np.median(delays)) if delays else None,
        "episodes": entries,
    }


def main():
    torch.set_num_threads(4)
    run = PROJECT_ROOT / "results/swat/transformer_v1_seed42"
    output = run / "attack_v0_evaluation"
    if output.exists():
        raise FileExistsError(output)
    checkpoint_path = run / "checkpoint.pt"
    thresholds = json.loads((run / "thresholds.json").read_text(encoding="utf-8"))
    training = json.loads((run / "metrics.json").read_text(encoding="utf-8"))
    preprocessing = training["preprocessing"]
    if (hashlib.sha256(checkpoint_path.read_bytes()).hexdigest() != thresholds["checkpoint_sha256"]
            or preprocessing["source_sha256"] != thresholds["normal_source_sha256"]
            or thresholds["score"] != "sensor_mse + actuator_error_fraction"
            or thresholds["alarm_rule"] != "score > threshold"):
        raise ValueError("Frozen model, preprocessing or threshold protocol mismatch")
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    model = MixedForecastTransformer(**checkpoint["config"])
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    source = PROJECT_ROOT / "data/raw/swat/SWaT_Dataset_Attack_v0.xlsx"
    print("Reading Attack v0", flush=True)
    times, labels, numeric, categorical = read_attack(source, preprocessing)
    print(f"Read {len(times)} rows. Scoring test windows.", flush=True)

    with TemporaryDirectory(dir=run) as temporary:
        staged = Path(temporary) / "evaluation"
        staged.mkdir()
        arrays = Path(temporary) / "test.npz"
        np.savez(arrays, numeric=numeric, categorical=categorical, timestamps=times)
        dataset = SwatForecastWindowDataset(arrays, model.sequence_length, allow_gaps=True)
        indices = dataset.starts + model.sequence_length
        scored_times, scored_labels = times[indices], labels[indices]
        positive = np.flatnonzero(labels)
        cuts = np.flatnonzero((np.diff(positive) != 1)
                              | (np.diff(times[positive]) != np.timedelta64(1, "s"))) + 1
        episodes = [(times[part[0]], times[part[-1]]) for part in np.split(positive, cuts) if len(part)]
        scores = score_split(model, arrays, allow_gaps=True)
        predictions = pd.DataFrame({"timestamp": scored_times, "attack": scored_labels})
        summary = {
            "source": source.name, "rows": len(times), "scored_rows": len(indices),
            "unscored_attack_rows": int(labels.sum() - scored_labels.sum()),
            "threshold_protocol": thresholds, "models": {},
        }
        figure, axes = plt.subplots(2, 1, sharex=True, figsize=(13, 6), layout="constrained")
        for axis, (name, values) in zip(axes, scores.items()):
            threshold = thresholds["models"][name]["threshold"]
            alarms = values > threshold
            predictions[f"{name}_score"] = values
            predictions[f"{name}_alarm"] = alarms
            summary["models"][name] = metrics(scored_labels, alarms, scored_times, episodes)
            axis.plot(scored_times, values, linewidth=0.55, label="Anomaly score")
            axis.axhline(threshold, color="black", linestyle="--", label="Frozen threshold")
            for index, (start, end) in enumerate(episodes):
                axis.axvspan(start, end, color="tab:red", alpha=0.25, label="Attack label" if index == 0 else None)
            axis.set(title=name.capitalize(), ylabel="Score", yscale="symlog", ylim=(0, None))
            axis.legend(loc="upper right")
        axes[-1].set_xlabel("Workbook time")
        figure.savefig(staged / "scores.png", dpi=150)
        plt.close(figure)
        predictions.to_csv(staged / "predictions.csv", index=False)
        (staged / "metrics.json").write_text(json.dumps(summary, indent=2, allow_nan=False), encoding="utf-8")
        staged.rename(output)
    for name, result in summary["models"].items():
        print(name, {key: value for key, value in result.items() if key != "episodes"})


if __name__ == "__main__":
    main()
