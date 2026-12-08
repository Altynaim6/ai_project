from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset


class ForecastWindowDataset(Dataset):
    def __init__(self, path, sequence_length=30):
        if sequence_length < 1:
            raise ValueError("Sequence length must be positive")

        with np.load(path, allow_pickle=False) as data:
            self.features = np.array(
                data["features"], dtype=np.float32, copy=True
            )
            self.timestamps = data["timestamps"].copy()
            self.labels = data["labels"].copy()
            self.feature_columns = data["feature_columns"].copy()

        if self.features.ndim != 2:
            raise ValueError("Expected features shaped [rows, features]")

        rows = len(self.features)

        if len(self.timestamps) != rows or len(self.labels) != rows:
            raise ValueError("Array lengths differ")

        if rows <= sequence_length:
            raise ValueError("Not enough rows for one forecast window")

        if not np.isfinite(self.features).all():
            raise ValueError("Non-finite feature values")

        timestamps = self.timestamps.astype("datetime64[s]")
        if np.isnat(timestamps).any():
            raise ValueError("Invalid timestamps")
        if not np.all(np.diff(timestamps) == np.timedelta64(1, "s")):
            raise ValueError("Expected continuous 1-second timestamps")

        self.sequence_length = sequence_length

    def __len__(self):
        return len(self.features) - self.sequence_length

    def __getitem__(self, index):
        if index < 0 or index >= len(self):
            raise IndexError(index)

        target_index = index + self.sequence_length

        # История не включает целевое наблюдение.
        history = self.features[index:target_index].copy()
        target = self.features[target_index].copy()

        return (
            torch.from_numpy(history),
            torch.from_numpy(target),
        )


class SwatForecastWindowDataset(Dataset):
    """Read one prepared split with separate sensor and actuator targets."""

    def __init__(self, path, sequence_length=30, allow_gaps=False):
        if not isinstance(sequence_length, int) or sequence_length < 1:
            raise ValueError("Sequence length must be a positive integer")
        with np.load(path, allow_pickle=False) as data:
            self.numeric = data["numeric"]
            self.categorical = data["categorical"]
            self.timestamps = data["timestamps"].astype("datetime64[s]")
        rows = len(self.timestamps)
        if (self.numeric.ndim != 2 or self.categorical.ndim != 2
                or len(self.numeric) != rows or len(self.categorical) != rows
                or rows <= sequence_length):
            raise ValueError("Invalid split shapes or insufficient rows")
        differences = np.diff(self.timestamps) / np.timedelta64(1, "s")
        if np.isnat(self.timestamps).any() or (differences <= 0).any():
            raise ValueError("Expected strictly increasing timestamps")
        gaps = np.flatnonzero(differences != 1) + 1
        if len(gaps) and not allow_gaps:
            raise ValueError("Expected continuous one-second timestamps")
        if not np.isfinite(self.numeric).all() or not np.isin(self.categorical, [0, 1, 2]).all():
            raise ValueError("Invalid SWaT feature values")
        self.sequence_length = sequence_length
        boundaries = np.r_[0, gaps, rows]
        self.starts = np.concatenate([
            np.arange(start, end - sequence_length, dtype=np.int64)
            for start, end in zip(boundaries[:-1], boundaries[1:])
        ])
        self.state_encoding = np.eye(3, dtype=np.float32)

    def __len__(self):
        return len(self.starts)

    def __getitem__(self, index):
        if index < 0 or index >= len(self):
            raise IndexError(index)
        index = self.starts[index]
        target = index + self.sequence_length
        states = self.state_encoding[self.categorical[index:target]]
        history = np.concatenate(
            [self.numeric[index:target], states.reshape(self.sequence_length, -1)], axis=1
        )
        return (
            torch.from_numpy(history),
            torch.tensor(self.numeric[target], dtype=torch.float32),
            torch.tensor(self.categorical[target], dtype=torch.long),
        )


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]

    for split in ("train", "validation"):
        dataset = ForecastWindowDataset(
            root / f"data/processed/hai/{split}_scaled.npz"
        )
        history, target = dataset[0]

        print(f"\n{split}:")
        print("Windows:", len(dataset))
        print("History shape:", tuple(history.shape))
        print("Target shape:", tuple(target.shape))
        print("First target timestamp:",
              dataset.timestamps[dataset.sequence_length])
