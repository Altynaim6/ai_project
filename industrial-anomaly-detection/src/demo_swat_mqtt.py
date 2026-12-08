"""Replay SWaT readings one at a time and verify local MQTT receipt."""

import argparse
from collections import deque
from contextlib import ExitStack
import hashlib
import json
from pathlib import Path
import subprocess
import threading
import time

import numpy as np
import paho.mqtt.client as mqtt
import pandas as pd
import torch

from src.config import PROJECT_ROOT
from src.evaluate_swat import read_attack
from src.mqtt_publisher import MqttPublisher
from src.train_swat_graph import SwatGraphForecaster


def stop_broker(broker):
    broker.terminate()
    try:
        broker.wait(timeout=5)
    except subprocess.TimeoutExpired:
        broker.kill()
        broker.wait()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=PROJECT_ROOT / "results/swat/mqtt_demo")
    parser.add_argument("--port", type=int, default=18883)
    parser.add_argument("--interval", type=float, default=0.02, help="Seconds between replayed observations")
    args = parser.parse_args()
    torch.set_num_threads(4)
    run = PROJECT_ROOT / "results/swat/graph_v1_seed42"
    meta = json.loads((run / "metrics.json").read_text(encoding="utf-8"))
    protocol = meta["gcn"]
    checkpoint_path = run / "gcn.pt"
    if hashlib.sha256(checkpoint_path.read_bytes()).hexdigest() != protocol["checkpoint_sha256"]:
        raise ValueError("GCN checkpoint does not match the saved threshold")
    threshold = protocol["threshold"]
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    model = SwatGraphForecaster(**checkpoint["config"]).eval()
    model.load_state_dict(checkpoint["state_dict"])
    saved = pd.read_csv(run / "attack_v0_comparison/predictions.csv", parse_dates=["timestamp"])
    first_alarm = int(np.flatnonzero(saved.gcn_alarm)[0])
    expected = saved.iloc[max(0, first_alarm - 60):first_alarm + 60].set_index("timestamp")
    start = expected.index[0] - pd.Timedelta(seconds=model.sequence_length)
    end = expected.index[-1]
    source = PROJECT_ROOT / "data/raw/swat/SWaT_Dataset_Attack_v0.xlsx"
    max_rows = int((end - saved.timestamp.iloc[0]).total_seconds()) + model.sequence_length + 1
    times, labels, sensors, states = read_attack(source, meta["preprocessing"], max_rows=max_rows)
    selected = (times >= start.to_datetime64()) & (times <= end.to_datetime64())
    times, labels, sensors, states = times[selected], labels[selected], sensors[selected], states[selected]
    if len(times) != len(expected) + model.sequence_length or not np.all(
        np.diff(times) == np.timedelta64(1, "s")
    ):
        raise ValueError("Expected a continuous replay segment with complete warmup")

    args.output.mkdir(parents=True, exist_ok=False)
    config = args.output / "mosquitto.conf"
    config.write_text(f"listener {args.port} 127.0.0.1\nallow_anonymous true\npersistence false\n",
                      encoding="ascii")
    prefix = "industrial/swat/gcn"
    subscribed, complete = threading.Event(), threading.Event()
    received = []
    expected_messages = len(expected) + int(expected.gcn_alarm.sum())
    subscriber = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2)
    subscriber.on_connect = lambda client, *_: client.subscribe(f"{prefix}/#", qos=1)

    def on_subscribe(client, userdata, mid, reasons, properties):
        if reasons and not any(reason.is_failure for reason in reasons):
            subscribed.set()

    def on_message(client, userdata, message):
        received.append({"topic": message.topic, "qos": message.qos,
                         "payload": json.loads(message.payload)})
        if len(received) >= expected_messages:
            complete.set()

    subscriber.on_subscribe = on_subscribe
    subscriber.on_message = on_message
    with ExitStack() as stack:
        broker_log = stack.enter_context((args.output / "broker.log").open("w"))
        broker = subprocess.Popen(
            [str(PROJECT_ROOT / "tools/mosquitto/mosquitto.exe"), "-c", str(config.resolve())],
            stdout=broker_log, stderr=subprocess.STDOUT,
            creationflags=subprocess.CREATE_NO_WINDOW,
        )
        stack.callback(stop_broker, broker)
        subscriber.connect_async("127.0.0.1", args.port)
        subscriber.loop_start()
        stack.callback(subscriber.loop_stop)
        stack.callback(subscriber.disconnect)
        if not subscribed.wait(10) or broker.poll() is not None:
            raise RuntimeError("Local broker subscription failed; see broker.log")
        publisher = MqttPublisher(args.output, port=args.port, topic_prefix=prefix, model_run="graph_v1_seed42/gcn")
        stack.callback(publisher.close)
        history = deque(maxlen=model.sequence_length)
        one_hot = np.eye(3, dtype=np.float32)
        with torch.inference_mode():
            for timestamp, label, sensor, state in zip(times, labels, sensors, states):
                if len(history) == model.sequence_length:
                    prediction, logits = model(torch.from_numpy(np.stack(history)).unsqueeze(0))
                    score = float((prediction[0] - torch.from_numpy(sensor)).square().mean()
                                  + (logits[0].argmax(-1) != torch.from_numpy(state)).float().mean())
                    reference = expected.loc[pd.Timestamp(timestamp)]
                    anomaly = score > threshold
                    if not np.isclose(score, reference.gcn_score, rtol=1e-5, atol=1e-6) or anomaly != reference.gcn_alarm:
                        raise ValueError(f"Streaming score differs from saved evaluation at {timestamp}")
                    publisher.submit({
                        "event_id": str(timestamp), "timestamp": str(timestamp), "score": score,
                        "threshold": threshold, "status": "ANOMALY" if anomaly else "NORMAL",
                        "attack_label": bool(label),
                    })
                    time.sleep(args.interval)
                history.append(np.concatenate([sensor, one_hot[state].ravel()]))
        delivery = publisher.close(timeout=10)
        complete.wait(10)

    outbox = [json.loads(line) for line in publisher.outbox_path.read_text(encoding="utf-8").splitlines()]
    sent = {event["event_id"]: (event["topic"], event["payload"], 1) for event in outbox}
    actual = {event["payload"]["event_id"]: (event["topic"], event["payload"], event["qos"]) for event in received}
    (args.output / "subscriber.jsonl").write_text(
        "".join(json.dumps(event) + "\n" for event in received), encoding="utf-8"
    )
    if (sent != actual or len(received) != expected_messages
            or delivery["broker_acknowledged"] != expected_messages):
        raise RuntimeError("MQTT subscriber messages differ from the outbox")
    summary = {
        "first_prediction": str(expected.index[0]), "last_prediction": str(expected.index[-1]),
        "threshold": threshold, "predictions": len(expected), "alerts": int(expected.gcn_alarm.sum()),
        "alerts_during_attack_labels": int((expected.gcn_alarm & expected.attack).sum()),
        "subscriber_received": len(received), "delivery": delivery,
    }
    rendered = json.dumps(summary, indent=2)
    (args.output / "summary.json").write_text(rendered + "\n", encoding="utf-8")
    print(rendered)


if __name__ == "__main__":
    main()
