"""Benchmark frozen SWaT inference and local MQTT delivery on CPU."""

import argparse
from contextlib import ExitStack
import csv
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import subprocess
from tempfile import TemporaryDirectory
import threading
from time import perf_counter
import winreg

import numpy as np
import paho.mqtt.client as mqtt
import torch

from src.analyze_swat_results import load_model
from src.config import PROJECT_ROOT
from src.demo_swat_mqtt import stop_broker
from src.models.transformer_mixed import MixedForecastTransformer
from src.mqtt_publisher import MqttPublisher
from src.train_swat_graph import SwatGraphForecaster
from src.window_dataset import SwatForecastWindowDataset


def latency_summary(seconds):
    milliseconds = np.asarray(seconds) * 1_000
    median, p95, p99 = np.percentile(milliseconds, [50, 95, 99])
    return {"samples": len(milliseconds), "median_ms": float(median), "p95_ms": float(p95),
            "p99_ms": float(p99), "max_ms": float(milliseconds.max())}


def forecast(model, history, numeric_width):
    if model is None:
        last = history[:, -1]
        return last[:, :numeric_width], last[:, numeric_width:].unflatten(-1, (-1, 3)).argmax(-1)
    numeric, logits = model(history)
    return numeric, logits.argmax(dim=-1)


def anomaly_score(predicted, predicted_states, numeric, states):
    return float((predicted - numeric).square().mean() + (predicted_states != states).float().mean())


class LocalSubscriber:
    def __init__(self, port):
        self.client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2)
        self.subscribed = threading.Event()
        self.received = threading.Event()
        self.target = None
        self.receipt_time = None
        self.message_ids = set()
        self.client.on_connect = lambda client, *_: client.subscribe("industrial/swat/latency/#", qos=1)
        self.client.on_subscribe = self.on_subscribe
        self.client.on_message = self.on_message
        self.client.connect_async("127.0.0.1", port)
        self.client.loop_start()

    def on_subscribe(self, client, userdata, mid, reasons, properties):
        if reasons and not any(reason.is_failure for reason in reasons):
            self.subscribed.set()

    def on_message(self, client, userdata, message):
        arrival = perf_counter()
        payload = json.loads(message.payload)
        if message.qos == 1:
            self.message_ids.add(payload["event_id"])
            if (payload["source_event_id"], payload["message_type"]) == self.target:
                self.receipt_time = arrival
                self.received.set()

    def close(self):
        self.client.disconnect()
        self.client.loop_stop()


@torch.inference_mode()
def benchmark_model(name, model, threshold, windows, warmup, samples, output, port, subscriber):
    width = windows[0][1].numel()
    for history, _, _ in windows[:warmup]:
        forecast(model, history, width)
    timings = {"inference": [], "through_submit": [], "through_subscriber": []}
    for history, _, _ in windows[warmup:]:
        start = perf_counter()
        forecast(model, history, width)
        timings["inference"].append(perf_counter() - start)

    log_dir = output / name
    log_dir.mkdir()
    publisher = MqttPublisher(log_dir, port=port, topic_prefix=f"industrial/swat/latency/{name}",
                              model_run=name)
    try:
        if not publisher.connected.wait(10):
            raise RuntimeError("MQTT publisher did not connect")
        for index, (history, numeric, states) in enumerate(windows):
            event_id = f"{name}-{index}"
            subscriber.received.clear()
            start = perf_counter()
            predicted, predicted_states = forecast(model, history, width)
            score = anomaly_score(predicted, predicted_states, numeric, states)
            alarm = score > threshold
            subscriber.target = (event_id, "alerts" if alarm else "predictions")
            publisher.submit({"event_id": event_id, "score": score, "threshold": threshold,
                              "status": "ANOMALY" if alarm else "NORMAL"})
            submitted = perf_counter()
            if not subscriber.received.wait(5):
                raise RuntimeError(f"No MQTT receipt for {event_id}")
            if index >= warmup:
                timings["through_submit"].append(submitted - start)
                timings["through_subscriber"].append(subscriber.receipt_time - start)
    finally:
        delivery = publisher.close(timeout=10)
    outbox = [json.loads(line)["event_id"] for line in publisher.outbox_path.read_text(encoding="utf-8").splitlines()]
    if delivery["unconfirmed"] or not set(outbox).issubset(subscriber.message_ids):
        raise RuntimeError(f"MQTT delivery verification failed for {name}")
    assert all(len(values) == samples for values in timings.values())
    return timings, delivery


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=18885)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    warmup, samples = 200, 5000
    root = PROJECT_ROOT / "results/swat"
    output = root / "latency_v1"
    if output.exists():
        raise FileExistsError(output)
    baseline = root / "transformer_v1_seed42"
    graph = root / "graph_v1_seed42"
    protocol = json.loads((baseline / "thresholds.json").read_text(encoding="utf-8"))
    graph_meta = json.loads((graph / "metrics.json").read_text(encoding="utf-8"))
    models = {"persistence": None,
              "transformer": load_model(baseline, "checkpoint.pt", MixedForecastTransformer, protocol)}
    models.update({name: load_model(graph, f"{name}.pt", SwatGraphForecaster, graph_meta[name])
                   for name in ("gcn", "hybrid")})
    thresholds = {**{name: entry["threshold"] for name, entry in protocol["models"].items()},
                  **{name: graph_meta[name]["threshold"] for name in ("gcn", "hybrid")}}
    dataset = SwatForecastWindowDataset(PROJECT_ROOT / "data/processed/swat/normal_v1/calibration.npz")
    indices = np.linspace(0, len(dataset) - 1, warmup + samples, dtype=int)
    windows = [(history.unsqueeze(0), numeric, states)
               for history, numeric, states in (dataset[int(index)] for index in indices)]
    with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0") as key:
        cpu = winreg.QueryValueEx(key, "ProcessorNameString")[0].strip()
    summary = {
        "environment": {"cpu": cpu, "logical_cpus": os.cpu_count(), "os": platform.platform(),
                        "python": platform.python_version(), "torch": str(torch.__version__),
                        "paho_mqtt": importlib.metadata.version("paho-mqtt"), "torch_threads": 1,
                        "broker": "local Mosquitto MQTT 3.1.1", "port": args.port},
        "protocol": {
            "warmup": warmup, "samples": samples, "batch_size": 1, "device": "cpu",
            "clock": "time.perf_counter", "input": "prebuilt, evenly spaced Normal v1 calibration windows",
            "inference": "forecast and actuator argmax",
            "through_submit": "forecast, anomaly score, decision, outbox write and publisher.submit",
            "through_subscriber": "from forecast start to local subscriber callback for prediction or alert",
            "qos": 1, "in_flight_observations": 1,
        },
        "models": {},
    }
    with TemporaryDirectory(dir=root) as temporary:
        staged = Path(temporary) / "latency"
        staged.mkdir()
        config = staged / "mosquitto.conf"
        config.write_text(f"listener {args.port} 127.0.0.1\nallow_anonymous true\npersistence false\n",
                          encoding="ascii")
        all_rows = []
        with ExitStack() as stack:
            log = stack.enter_context((staged / "broker.log").open("w"))
            broker = subprocess.Popen(
                [str(PROJECT_ROOT / "tools/mosquitto/mosquitto.exe"), "-c", str(config)],
                stdout=log, stderr=subprocess.STDOUT, creationflags=subprocess.CREATE_NO_WINDOW,
            )
            stack.callback(stop_broker, broker)
            subscriber = LocalSubscriber(args.port)
            stack.callback(subscriber.close)
            if not subscriber.subscribed.wait(10) or broker.poll() is not None:
                raise RuntimeError("Local MQTT subscription failed")
            for name, model in models.items():
                timings, delivery = benchmark_model(
                    name, model, thresholds[name], windows, warmup, samples, staged, args.port, subscriber
                )
                statistics = {mode: latency_summary(values) for mode, values in timings.items()}
                summary["models"][name] = {"latency": statistics, "mqtt": delivery}
                print(name, json.dumps(statistics), flush=True)
                all_rows.extend((name, mode, index, value * 1_000)
                                for mode, values in timings.items() for index, value in enumerate(values, 1))
        with (staged / "samples.csv").open("w", newline="", encoding="utf-8") as stream:
            writer = csv.writer(stream)
            writer.writerow(["model", "measurement", "sample", "latency_ms"])
            writer.writerows(all_rows)
        (staged / "metrics.json").write_text(json.dumps(summary, indent=2, allow_nan=False), encoding="utf-8")
        staged.rename(output)


if __name__ == "__main__":
    main()
