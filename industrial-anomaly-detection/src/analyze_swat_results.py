"""Retrospective diagnostics for the frozen SWaT comparison."""

import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score, roc_auc_score
from torch.utils.data import DataLoader, Subset

from src.config import PROJECT_ROOT
from src.evaluate_swat import metrics, read_attack
from src.models.transformer_mixed import MixedForecastTransformer
from src.train_swat_graph import SwatGraphForecaster
from src.window_dataset import SwatForecastWindowDataset


MODELS = ("persistence", "transformer", "gcn", "hybrid")
LONG_EPISODE = ("2015-12-31T01:17:08", "2015-12-31T11:15:27")


def expected_detections(lengths, fpr):
    """Expected count for independent per-second alarms at the given rate."""
    lengths = np.asarray(lengths)
    if fpr == 1:
        return float(np.count_nonzero(lengths))
    return float((-np.expm1(lengths * np.log1p(-fpr))).sum())


def operating_metrics(labels, scores, alarms, times, episodes):
    result = metrics(labels, alarms, times, episodes)
    result.pop("episodes")
    prevalence = float(labels.mean())
    lengths = [np.count_nonzero((times >= start) & (times <= end)) for start, end in episodes]
    result.update(
        auroc=float(roc_auc_score(labels, scores)),
        auprc_average_precision=float(average_precision_score(labels, scores)),
        youden=result["recall"] - result["false_positive_rate"],
        precision_lift=result["precision"] / prevalence,
        expected_random_detected_episodes=expected_detections(lengths, result["false_positive_rate"]),
    )
    return result


def temporal_tables(frame, episodes, output):
    normal = frame.loc[~frame.attack].set_index("timestamp")
    alarm_columns = [f"{name}_alarm" for name in MODELS]
    fig, axes = plt.subplots(2, 1, figsize=(13, 6), sharex=True, layout="constrained")
    for hours, axis in zip((1, 6), axes):
        bins = normal[alarm_columns].resample(f"{hours}h")
        rates = bins.mean()
        rates["normal_seconds"] = bins.size()
        rates.to_csv(output / f"normal_alarms_{hours}h.csv")
        for name in MODELS:
            axis.step(rates.index, rates[f"{name}_alarm"] * 100, where="post", label=name)
        for start, end in episodes:
            axis.axvspan(start, end, color="black", alpha=0.07)
        axis.set(ylabel=f"{hours} h normal alarms (%)", ylim=(0, 102))
    axes[0].legend(ncols=4)
    axes[-1].set_xlabel("Workbook time (shading marks labelled episodes)")
    fig.savefig(output / "normal_alarms.png", dpi=150)
    plt.close(fig)
    rows = []
    hour = pd.Timedelta(hours=1)
    for start, end in episodes:
        before = normal.loc[(normal.index >= pd.Timestamp(start) - hour) & (normal.index < start)]
        after = normal.loc[(normal.index > end) & (normal.index <= pd.Timestamp(end) + hour)]
        for name in MODELS:
            column = f"{name}_alarm"
            rows.append(dict(model=name, start=str(start), end=str(end), before_seconds=len(before),
                             after_seconds=len(after), before_fpr=before[column].mean(),
                             after_fpr=after[column].mean(),
                             change=after[column].mean() - before[column].mean()))
    pd.DataFrame(rows).to_csv(output / "around_episodes.csv", index=False)


def channel_diagnostics(dataset, mask, expected, models, columns, split):
    """Reconcile weighted channel means against frozen total scores."""
    indices = np.flatnonzero(mask)
    totals = {name: np.zeros(len(columns)) for name in MODELS}
    offset = 0
    with torch.inference_mode():
        for history, numeric, states in DataLoader(Subset(dataset, indices.tolist()), batch_size=256):
            width = numeric.shape[1]
            latest = history[:, -1]
            forecasts = {
                "persistence": (latest[:, :width], latest[:, width:].unflatten(-1, (-1, 3)).argmax(-1)),
            }
            for name, model in models.items():
                values, logits = model(history)
                forecasts[name] = values, logits.argmax(dim=-1)
            for name, (values, classes) in forecasts.items():
                numeric_error = (values - numeric).square()
                state_error = (classes != states).float()
                if expected is not None:
                    score = (numeric_error.mean(1) + state_error.mean(1)).numpy()
                    np.testing.assert_allclose(score, expected[name][offset:offset + len(score)],
                                               rtol=1e-5, atol=1e-6)
                contribution = torch.cat(
                    [numeric_error / width, state_error / states.shape[1]], dim=1
                )
                totals[name] += contribution.sum(dim=0, dtype=torch.float64).numpy()
            offset += len(history)
    return pd.DataFrame([
        dict(split=split, model=name, channel=channel, seconds=offset,
             mean_score_contribution=value / offset, share=value / values.sum())
        for name, values in totals.items() for channel, value in zip(columns, values)
    ])


def load_model(run, filename, model_class, protocol):
    path = run / filename
    if hashlib.sha256(path.read_bytes()).hexdigest() != protocol["checkpoint_sha256"]:
        raise ValueError(f"Checkpoint hash mismatch for {path}")
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    model = model_class(**checkpoint["config"])
    model.load_state_dict(checkpoint["state_dict"])
    return model.eval()


def main():
    torch.set_num_threads(4)
    root = PROJECT_ROOT / "results/swat"
    output = root / "analysis_v1"
    if output.exists():
        raise FileExistsError(output)
    graph = root / "graph_v1_seed42"
    transformer = root / "transformer_v1_seed42"
    comparison = graph / "attack_v0_comparison"
    frame = pd.read_csv(comparison / "predictions.csv", parse_dates=["timestamp"])
    saved = json.loads((comparison / "metrics.json").read_text())
    saved = saved.get("models", saved)
    graph_meta = json.loads((graph / "metrics.json").read_text())
    protocol = json.loads((transformer / "thresholds.json").read_text())
    preprocessing = graph_meta["preprocessing"]
    labels = frame.attack.to_numpy()
    times = frame.timestamp.to_numpy(dtype="datetime64[s]")
    episodes = [(np.datetime64(row["start"]), np.datetime64(row["end"]))
                for row in saved["transformer"]["episodes"]]
    long_episode = tuple(map(np.datetime64, LONG_EPISODE))
    if long_episode not in episodes:
        raise ValueError("Reference long episode absent from frozen evaluation")
    retained = (times < long_episode[0]) | (times > long_episode[1])
    summary, episode_rows = {}, []
    for scope, mask, scope_episodes in (
        ("all", np.ones(len(frame), dtype=bool), episodes),
        ("without_long_episode", retained, [pair for pair in episodes if pair != long_episode]),
    ):
        prevalence = float(labels[mask].mean())
        summary[scope] = dict(seconds=int(mask.sum()), prevalence=prevalence,
                              always_alarm_f1=2 * prevalence / (1 + prevalence),
                              random_auroc=0.5, random_auprc=prevalence,
                              random_f1_at_half_alarm_rate=prevalence / (prevalence + 0.5),
                              models={})
        for name in MODELS:
            alarms = frame[f"{name}_alarm"].to_numpy()
            scores = frame[f"{name}_score"].to_numpy()
            threshold = (graph_meta[name] if name in ("gcn", "hybrid")
                         else protocol["models"][name])["threshold"]
            np.testing.assert_array_equal(alarms, scores > threshold)
            summary[scope]["models"][name] = operating_metrics(
                labels[mask], scores[mask], alarms[mask], times[mask], scope_episodes
            )
            if scope == "all":
                for start, end in episodes:
                    inside = (times >= start) & (times <= end)
                    episode_rows.append(dict(model=name, start=str(start), end=str(end),
                                             scored_seconds=int(inside.sum()),
                                             recall=float(alarms[inside].mean())))
    print(json.dumps(summary, indent=2), flush=True)
    models = {"transformer": load_model(transformer, "checkpoint.pt", MixedForecastTransformer, protocol)}
    models.update({name: load_model(graph, f"{name}.pt", SwatGraphForecaster, graph_meta[name])
                   for name in ("gcn", "hybrid")})
    source = PROJECT_ROOT / "data/raw/swat/SWaT_Dataset_Attack_v0.xlsx"
    print("Reading workbook for channel diagnostics", flush=True)
    raw_times, raw_labels, numeric, categorical = read_attack(source, preprocessing)
    columns = preprocessing["sensor_columns"] + preprocessing["actuator_columns"]
    with TemporaryDirectory(dir=root) as temporary:
        arrays = Path(temporary) / "attack.npz"
        np.savez(arrays, timestamps=raw_times, numeric=numeric, categorical=categorical)
        dataset = SwatForecastWindowDataset(arrays, allow_gaps=True)
        targets = dataset.starts + dataset.sequence_length
        np.testing.assert_array_equal(raw_times[targets], times)
        np.testing.assert_array_equal(raw_labels[targets], labels)
        expected = {name: frame.loc[~labels, f"{name}_score"].to_numpy() for name in MODELS}
        calibration = SwatForecastWindowDataset(
            PROJECT_ROOT / "data/processed/swat/normal_v1/calibration.npz"
        )
        print("Attributing score by channel", flush=True)
        channels = pd.concat([
            channel_diagnostics(dataset, ~labels, expected, models, columns, "attack_v0_normal"),
            channel_diagnostics(calibration, np.ones(len(calibration), dtype=bool),
                                None, models, columns, "calibration"),
        ])
        staged = Path(temporary) / "analysis"
        staged.mkdir()
        channels.to_csv(staged / "channel_contributions.csv", index=False)
        pd.DataFrame(episode_rows).to_csv(staged / "episode_recall.csv", index=False)
        temporal_tables(frame, episodes, staged)
        (staged / "metrics.json").write_text(json.dumps(summary, indent=2, allow_nan=False), encoding="utf-8")
        staged.rename(output)


if __name__ == "__main__":
    main()
