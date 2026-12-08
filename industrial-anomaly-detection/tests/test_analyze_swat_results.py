import numpy as np
import pytest

from src.analyze_swat_results import expected_detections, operating_metrics
from src.window_dataset import SwatForecastWindowDataset


def test_random_episode_detection_baseline():
    assert expected_detections([0, 1, 2], 0.5) == pytest.approx(1.25)
    assert expected_detections([0, 1, 2], 0) == 0
    assert expected_detections([0, 1, 2], 1) == 2


def test_metrics_use_fixed_alarms_and_rank_continuous_scores():
    times = np.datetime64("2015-12-29T00:00:00") + np.arange(4).astype("timedelta64[s]")
    labels = np.array([False, False, True, True])
    scores = np.array([0.1, 0.7, 0.8, 0.9])
    alarms = scores > 0.75
    result = operating_metrics(labels, scores, alarms, times, [(times[2], times[3])])
    assert result["auroc"] == result["auprc_average_precision"] == 1
    assert result["youden"] == 1 and result["precision_lift"] == 2
    assert result["expected_random_detected_episodes"] == 0


def test_diagnostic_windows_exclude_future_and_do_not_cross_gaps(tmp_path):
    path = tmp_path / "split.npz"
    offsets = np.array([0, 1, 2, 5, 6, 7]).astype("timedelta64[s]")
    np.savez(path, numeric=np.arange(6, dtype=np.float32)[:, None],
             categorical=np.zeros((6, 1), dtype=np.uint8),
             timestamps=np.datetime64("2015-12-29T00:00:00") + offsets)
    dataset = SwatForecastWindowDataset(path, sequence_length=2, allow_gaps=True)
    assert dataset.starts.tolist() == [0, 3]
    history, target, _ = dataset[1]
    assert history[:, 0].tolist() == [3, 4]
    assert target.item() == 5
