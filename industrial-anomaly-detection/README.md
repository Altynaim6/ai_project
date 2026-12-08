# Industrial Cyber Physical Anomaly Detection

**Selected topic:** Cyber-Physical Anomaly Detection in Industrial Control Systems via Sensor-Actuator Sequence Mining  
**Student:** Altynai Munduzbaeva  
**Project number:** 16  
**GitHub:** [Altynaim6/ai_project](https://github.com/Altynaim6/ai_project)

This Python research project studies inconsistencies between industrial sensor measurements and actuator states. The intended system processes signals, compares detection models, preserves prediction history and publishes warnings.

## Reproduce the SWaT experiment

Use Windows PowerShell from the `industrial-anomaly-detection` directory. Start in a fresh project copy if these output paths already exist. Each stage reserves its output path so that a repeat run cannot replace a saved experiment.

### Inputs and environment

From the December 2015 SWaT A1/A2 release, place these two workbooks from the `Physical` folder in `data/raw/swat/`. The raw data directory is excluded from Git.

- `SWaT_Dataset_Normal_v1.xlsx`
- `SWaT_Dataset_Attack_v0.xlsx`

The recorded run uses 64-bit Python 3.12.10 and CPU PyTorch. For a new environment, install 64-bit Python 3.12 and make it available as `python` in PowerShell. Confirm that `python --version` reports Python 3.12 before creating the environment.

```powershell
python --version
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install numpy==2.5.4 pandas==3.1.1 scikit-learn==1.9.1 openpyxl==3.1.5 matplotlib==3.11.2 paho-mqtt==2.2.0
.\.venv\Scripts\python.exe -m pip install torch==2.15.0+cpu --index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\python.exe -m pip check
```

For the MQTT demonstration, put the Windows Mosquitto 2.1.2 executable and its accompanying DLLs in `tools/mosquitto/`. The script starts its own broker on loopback, so the default port 18883 must be available. Pass `--port` to use another local port.

### Prepare, train, calibrate and compare

Run the commands in order. Stop at the first failed command. Reading the workbooks and training the models can take several minutes on a CPU.

```powershell
.\.venv\Scripts\python.exe -m src.prepare_swat
.\.venv\Scripts\python.exe -m src.train_swat
.\.venv\Scripts\python.exe -m src.calibrate_swat
.\.venv\Scripts\python.exe -m src.train_swat_graph
.\.venv\Scripts\python.exe -m src.evaluate_swat
.\.venv\Scripts\python.exe -m src.compare_swat_graph
```

Preparation writes 346,500 training rows and 74,250 rows each for validation and calibration to `data/processed/swat/normal_v1/`. Scaling is fitted on the training rows. Forecast windows use 30 preceding seconds and stay within a continuous recording segment. The Transformer, GCN and hybrid each train for three epochs with seed 42 and every fifth training window. The graph connects equipment tags within each of six stages. Its 221 edges represent stage membership. Each threshold is the 99th percentile of that model's calibration scores.

The first evaluation writes the last-observation and Transformer results under `results/swat/transformer_v1_seed42/attack_v0_evaluation/`. The comparison checks that the GCN and hybrid use the same timestamps and labels and writes `comparison.csv`, `metrics.json` and `predictions.csv` under `results/swat/graph_v1_seed42/attack_v0_comparison/`. The retrospective comparison covers 449,859 forecast targets and 35 labelled episodes. F1 is per second, false alarms count only normal seconds and median delay is calculated among detected episodes.

| Model | F1 | False alarms | Detected episodes | Median delay |
|---|---:|---:|---:|---:|
| Last observation | 0.016 | 4,621 (1.17%) | 33 / 35 | 52 s |
| Transformer | 0.246 | 301,011 (76.16%) | 32 / 35 | 0 s |
| GCN | 0.252 | 293,877 (74.35%) | 33 / 35 | 0 s |
| GCN + Transformer | 0.250 | 290,912 (73.60%) | 30 / 35 | 0 s |

### Verify the streaming MQTT demonstration

```powershell
.\.venv\Scripts\python.exe -m src.demo_swat_mqtt
Get-Content results/swat/mqtt_demo/summary.json
```

The replay selects a 120-prediction segment around the first saved GCN alarm and recomputes scores using the frozen model and threshold. The recorded demonstration yielded 120 forecasts and one alert in `industrial/swat/gcn/alerts`. The alert occurred on a second labelled Normal. The script checks that the subscriber received all 121 QoS 1 messages and compares the topic and payload against the outbox. The subscriber log and broker acknowledgements are saved beside the summary. Use `--output` with an unused directory for another demonstration.

## HAI dataset and experimental limits

The earlier prototype used [HAI 20.07](https://github.com/icsdataset/hai), a publicly available ICS dataset from a testbed augmented with hardware-in-the-loop simulation. The findings below apply to HAI.

The selected schema has 59 channels: 55 numeric and four binary. Time and attack labels are excluded from features. The data have one-second observation intervals.

Forecast v2 uses normal train1 data and the normal portion of the first 70% of train2 for training. The next 15% is validation and the last 15% is separate calibration. Attack observations and 300-second guards are excluded from normal training. Windows never cross gaps, source boundaries or excluded intervals. Numeric scaling fits normal training data only and applies an engineering-range floor; binary inputs retain 0/1.

The manifests record historical stages. Some reservation records describe test2 as unopened at that earlier time. **Test2 has since been inspected and evaluated; it is not currently a fresh blind test.** A warning identifies an unusual observation, not proof of a cyberattack.

### HAI environment

Development uses Windows, PowerShell and Python 3.12.10. Keep using the existing `.venv` if it is already configured. For a new data-pipeline environment, run from `industrial-anomaly-detection`:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install numpy pandas scikit-learn joblib pytest openpyxl
.\.venv\Scripts\python.exe -m pip install torch --index-url https://download.pytorch.org/whl/cpu
```

Activation is optional because commands use the environment's Python directly. Select alternative PyTorch builds using the [official installation guide](https://pytorch.org/get-started/locally/).

`requirements.txt` is the existing full Windows development snapshot, including dependencies for later stages. It is not a minimal cross-platform dependency list. Its pinned CPU torch build uses the PyTorch wheel index. The minimal installation above does not claim exact reproduction of the full development environment.

### HAI input files and inspection

Obtain HAI 20.07 from its official repository and place development recordings at:

```text
data/raw/hai/train1.csv
data/raw/hai/train2.csv
```

Raw data and generated arrays are excluded from Git. The small synthetic fixture is included and can be inspected without downloading HAI:

```powershell
.\.venv\Scripts\python.exe src\inspect_dataset.py tests\fixtures\sample_sensor_data.csv
```

HAI uses a semicolon delimiter. After obtaining the files:

```powershell
.\.venv\Scripts\python.exe src\inspect_dataset.py data\raw\hai\train1.csv --sep ";"
.\.venv\Scripts\python.exe src\check_hai.py data\raw\hai\train1.csv
.\.venv\Scripts\python.exe src\check_hai.py data\raw\hai\train2.csv
```

Review timestamp order, continuity, missing/non-numeric/infinite values and attack-label validity before preparation.

### Prepare a new HAI version

`prepare_v2` refuses to overwrite an existing output, artifact, report or split-manifest version. Historical manifests are retained in this repository, so running the default preparation version can raise `FileExistsError` even in a new clone.

Use an unused version name:

```powershell
.\.venv\Scripts\python.exe -c "from src.prepare_hai_v2 import prepare_v2; prepare_v2(version='hai_mixed_v2_local')"
```

Outputs:

```text
data/processed/hai_mixed_v2_local/                 # train / validation / calibration NPZ
artifacts/hai/preprocessing_hai_mixed_v2_local/    # scaler bundle and metadata
reports/hai_mixed_v2_local/                       # input audit and scaling summary
manifests/hai_mixed_v2_local_split.json           # preparation protocol
```

Choose another name if this version already exists. Do not delete historical records just to rerun preparation. Later training scripts must use the matching data/preprocessing version; they do not automatically switch to `_local` outputs.

### HAI data pipeline tests

```powershell
.\.venv\Scripts\python.exe -m pytest tests\test_hai_v2.py -q
```

These tests use synthetic data and check the scaling floor, attack guards, continuous windows and split isolation without requiring downloaded HAI data.

## Repository structure

| Path | Purpose |
|---|---|
| `configs/base.json` | General defaults; its SWaT setting retains the original project target |
| `configs/hai_20_07_schema.json` | Selected HAI inputs and channel semantics |
| `src/` | Data preparation, training, calibration, evaluation and MQTT replay |
| `tests/test_hai_v2.py` | Independent v2 data-pipeline checks |
| `tests/fixtures/` | Small synthetic inspection example |
| `manifests/` | Historical split, reservation and overlap audit records |

## Files kept outside Git

Ignore rules exclude environments, raw/prepared data, model artifacts, generated result histories, document outputs, temporary builds/tests, archives and downloaded tools. Selected final metrics, figures and reports can be curated for the documentation commit. Ignore rules do not remove already tracked files.

Follow the dataset source's terms when obtaining or redistributing data.
