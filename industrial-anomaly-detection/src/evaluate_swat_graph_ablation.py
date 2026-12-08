"""Evaluate the frozen PyG graph ablation on the existing Attack v0 recording."""

import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
import torch

from src.analyze_swat_results import LONG_EPISODE, operating_metrics
from src.config import PROJECT_ROOT
from src.evaluate_swat import read_attack
from src.train_swat_graph_ablation import GeometricForecast
from src.train_swat_v2 import aggregate
from src.window_dataset import SwatForecastWindowDataset


@torch.inference_mode()
def evaluation_errors(model, dataset, batch_size):
    """Reuse the spatial token for an observation across overlapping windows."""
    model.eval()
    numeric = torch.from_numpy(dataset.numeric)
    states = torch.from_numpy(dataset.categorical).long()
    encoding = torch.eye(3, dtype=numeric.dtype)
    features = torch.cat([numeric, encoding[states].flatten(1)], dim=1)
    tokens = torch.cat([
        model.backbone.spatial_tokens(batch) for batch in features.split(8192)
    ])
    length = model.sequence_length
    targets = torch.from_numpy(dataset.starts) + length
    offsets = torch.arange(-length if model.backbone.temporal else -1, 0)
    batches = []
    for batch_index, target in enumerate(targets.split(batch_size)):
        history_indices = target[:, None] + offsets
        residual, logits = model.backbone.forecast_tokens(tokens[history_indices])
        last = features[target - 1]
        values = last[:, :model.sensors] + residual
        logits = logits + model.bias * last[:, model.sensors:].reshape_as(logits)
        if batch_index == 0:
            direct_indices = target[:, None] + torch.arange(-length, 0)
            direct_values, direct_logits = model(features[direct_indices])
            torch.testing.assert_close(values, direct_values, atol=1e-6, rtol=1e-5)
            torch.testing.assert_close(logits, direct_logits, atol=1e-6, rtol=1e-5)
        batches.append(torch.cat([(values - numeric[target]).square(),
                                  (logits.argmax(-1) != states[target]).float()], dim=1).numpy())
    return np.concatenate(batches)


def main():
    root = PROJECT_ROOT / "results/swat"
    training = root / "graph_ablation_training_v1"
    output = root / "graph_ablation_v1"
    if output.exists():
        raise FileExistsError(output)
    path = training / "protocol.json"
    protocol = json.loads(path.read_text(encoding="utf-8"))
    graphs = json.loads((training / "graph.json").read_text(encoding="utf-8"))
    config = protocol["config"]
    torch.set_num_threads(config["torch_threads"])
    print("Reading Attack v0 after freezing the graph ablation protocol", flush=True)
    source = PROJECT_ROOT / "data/raw/swat/SWaT_Dataset_Attack_v0.xlsx"
    raw_times, raw_labels, numeric, categorical = read_attack(source, protocol["preprocessing"])
    reference = root / "graph_v1_seed42/attack_v0_comparison"
    earlier = json.loads((reference / "metrics.json").read_text(encoding="utf-8"))
    earlier = earlier.get("models", earlier)
    episodes = [(np.datetime64(row["start"]), np.datetime64(row["end"]))
                for row in earlier["transformer"]["episodes"]]
    long_episode = tuple(map(np.datetime64, LONG_EPISODE))
    rows = []
    with TemporaryDirectory(dir=root) as temporary:
        staged = Path(temporary) / "evaluation"
        staged.mkdir()
        arrays = Path(temporary) / "attack.npz"
        np.savez(arrays, timestamps=raw_times, numeric=numeric, categorical=categorical)
        dataset = SwatForecastWindowDataset(arrays, config["sequence_length"], allow_gaps=True)
        indices = dataset.starts + dataset.sequence_length
        times, labels = raw_times[indices], raw_labels[indices]
        original = pd.read_csv(reference / "predictions.csv", parse_dates=["timestamp"],
                               usecols=["timestamp", "attack"])
        np.testing.assert_array_equal(times, original.timestamp.to_numpy(dtype="datetime64[s]"))
        np.testing.assert_array_equal(labels, original.attack)
        predictions = pd.DataFrame({"timestamp": times, "attack": labels})
        retained = (times < long_episode[0]) | (times > long_episode[1])
        for run in protocol["runs"]:
            family, graph, seed = run["family"], run["graph"], run["seed"]
            checkpoint = training / run["checkpoint"]
            if hashlib.sha256(checkpoint.read_bytes()).hexdigest() != run["checkpoint_sha256"]:
                raise ValueError(f"Checkpoint hash mismatch: {checkpoint.name}")
            model = GeometricForecast(family, graphs[graph], run["width"], config)
            state = torch.load(checkpoint, map_location="cpu", weights_only=True)
            np.testing.assert_array_equal(state["backbone.edge_index"].T.numpy(),
                                          np.asarray(graphs[graph]["arcs"], dtype=np.int64).reshape(-1, 2))
            model.load_state_dict(state)
            errors = evaluation_errors(model, dataset, config["batch_size"])
            calibration = run["calibration"]
            scores = aggregate(errors, np.array(calibration["mean"]), np.array(calibration["scale"]),
                               calibration["aggregation"], config["top_k"])
            alarms = scores > calibration["threshold"]
            if not np.isfinite(scores).all():
                raise ValueError(f"Nonfinite scores: {checkpoint.name}")
            predictions[f"{checkpoint.stem}_score"] = scores
            predictions[f"{checkpoint.stem}_alarm"] = alarms
            for scope, mask, groups in (
                ("all", np.ones(len(times), dtype=bool), episodes),
                ("without_long_episode", retained, [pair for pair in episodes if pair != long_episode]),
            ):
                values = operating_metrics(labels[mask], scores[mask], alarms[mask], times[mask], groups)
                rows.append(dict(family=family, graph=graph, seed=seed, scope=scope,
                                 arcs=len(graphs[graph]["arcs"]), **values))
            print(checkpoint.stem, {key: rows[-2][key] for key in ("auroc", "f1", "false_positive_rate")},
                  flush=True)
        metrics = pd.DataFrame(rows)
        metrics.to_csv(staged / "per_seed.csv", index=False)
        grouped = metrics.groupby(["family", "graph", "scope"])[
            ["auroc", "auprc_average_precision", "f1", "false_positive_rate", "recall", "episodes_detected"]
        ].agg(["mean", "std", "count"])
        grouped.columns = ["_".join(pair) for pair in grouped.columns]
        grouped.to_csv(staged / "summary.csv")
        measures = ["auroc", "auprc_average_precision", "f1", "false_positive_rate"]
        index = ["family", "seed", "scope"]
        control = metrics.loc[metrics.graph.eq("identity"), index + measures]
        paired = metrics.merge(control, on=index, suffixes=("", "_identity"), validate="many_to_one")
        for measure in measures:
            paired[f"delta_{measure}"] = paired[measure] - paired[f"{measure}_identity"]
        paired[index + ["graph", *(f"delta_{measure}" for measure in measures)]].to_csv(
            staged / "paired_deltas.csv", index=False
        )
        predictions.to_csv(staged / "predictions.csv.gz", index=False)
        (staged / "provenance.json").write_text(json.dumps({
            "protocol_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "graph_sha256": hashlib.sha256((training / "graph.json").read_bytes()).hexdigest(),
            "test_seconds": len(times), "episodes": len(episodes),
            "interpretation": "Retrospective frozen evaluation on the previously examined Attack v0",
        }, indent=2), encoding="utf-8")
        staged.rename(output)


if __name__ == "__main__":
    main()
