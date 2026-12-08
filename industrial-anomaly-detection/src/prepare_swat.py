"""Prepare chronological SWaT Normal v1 splits for next-step forecasting."""

import hashlib
import json
import re
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
from openpyxl import load_workbook
from sklearn.preprocessing import StandardScaler

from src.config import PROJECT_ROOT


def prepare_normal(source, output):
    source, output = Path(source), Path(output)
    if output.exists():
        raise FileExistsError(output)
    if source.name != "SWaT_Dataset_Normal_v1.xlsx":
        raise ValueError("Expected the SWaT Normal v1 workbook")
    with source.open("rb") as stream:
        source_hash = hashlib.file_digest(stream, "sha256").hexdigest()

    workbook = load_workbook(source, read_only=True, data_only=True)
    try:
        rows = workbook["Normal.csv"].values
        next(rows)
        header = [str(cell).strip() for cell in next(rows)]
        if len(header) != 53 or len(set(header)) != 53:
            raise ValueError("Expected 53 distinct columns")
        if (header[0], header[-1]) != ("Timestamp", "Normal/Attack"):
            raise ValueError("Unexpected timestamp or label column")
        columns = header[1:-1]
        frame = pd.DataFrame.from_records(rows, columns=header)
    finally:
        workbook.close()
    if len(frame) != 495_000 or not frame[header[-1]].str.strip().eq("Normal").all():
        raise ValueError("Unexpected Normal v1 row count or labels")
    parsed = pd.to_datetime(
        frame[header[0]].str.strip(), format="%d/%m/%Y %I:%M:%S %p", errors="raise"
    )
    timestamps = parsed.to_numpy(dtype="datetime64[s]")
    if np.isnat(timestamps).any() or not np.all(np.diff(timestamps) == np.timedelta64(1, "s")):
        raise ValueError("Expected continuous one-second observations")
    values = frame[columns].to_numpy(dtype=np.float64)
    if not np.isfinite(values).all():
        raise ValueError("All channels must contain finite values")

    actuator = [i for i, name in enumerate(columns) if re.fullmatch(r"(MV|P|UV)\d+", name)]
    sensor = [i for i in range(len(columns)) if i not in actuator]
    states = values[:, actuator]
    if not np.isin(states, [0, 1, 2]).all():
        raise ValueError("Unexpected actuator state")
    states = states.astype(np.uint8)
    train_end = len(frame) * 70 // 100
    validation_end = len(frame) * 85 // 100
    sensors = values[:, sensor]
    scaler = StandardScaler().fit(sensors[:train_end])
    scaled = scaler.transform(sensors).astype(np.float32)
    if not np.isfinite(scaled).all():
        raise ValueError("Scaled values must be finite")

    boundaries = {
        "train": (0, train_end),
        "validation": (train_end, validation_end),
        "calibration": (validation_end, len(frame)),
    }
    metadata = {
        "source": source.name,
        "source_sha256": source_hash,
        "timestamp_timezone": "unspecified in workbook",
        "reserved_test": "SWaT_Dataset_Attack_v0.xlsx",
        "sensor_columns": [columns[i] for i in sensor],
        "actuator_columns": [columns[i] for i in actuator],
        "actuator_codes": [0, 1, 2],
        "sensor_mean_train": scaler.mean_.tolist(),
        "sensor_scale_train": scaler.scale_.tolist(),
        "constant_sensors_train": [columns[i] for i, var in zip(sensor, scaler.var_) if var == 0],
        "splits": {},
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as staged:
        payload = Path(staged) / output.name
        payload.mkdir()
        for split, (start, stop) in boundaries.items():
            np.savez(
                payload / f"{split}.npz",
                numeric=scaled[start:stop],
                categorical=states[start:stop],
                timestamps=timestamps[start:stop],
            )
            metadata["splits"][split] = {
                "start_row": start,
                "stop_row_exclusive": stop,
                "rows": stop - start,
                "first_timestamp": str(timestamps[start]),
                "last_timestamp": str(timestamps[stop - 1]),
            }
        (payload / "manifest.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
        payload.rename(output)
    return metadata


if __name__ == "__main__":
    result = prepare_normal(
        PROJECT_ROOT / "data/raw/swat/SWaT_Dataset_Normal_v1.xlsx",
        PROJECT_ROOT / "data/processed/swat/normal_v1",
    )
    print(json.dumps(result["splits"], indent=2))
