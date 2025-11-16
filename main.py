# main.py
import os
import json
from quixstreams import Application
from model import FluctuationDetector

# === CONFIG ===
INPUT_TOPIC = "ipdr-topic"
OUTPUT_TOPIC = "anomalies"
BOOTSTRAP = os.getenv("REDPANDA_BROKERS", "localhost:9092")
TRAIN_FIRST = os.getenv("TRAIN", "true").lower() == "true"

app = Application(broker_address=BOOTSTRAP)
input_topic = app.topic(INPUT_TOPIC, value_deserializer="json")
output_topic = app.topic(OUTPUT_TOPIC, value_serializer="json")

detector = FluctuationDetector()

# === TRAINING (only once) ===
if TRAIN_FIRST:
    print("Collecting data for training...")
    records = []
    with app.get_consumer() as consumer:
        consumer.subscribe([INPUT_TOPIC])
        while len(records) < 50_000:
            result = consumer.poll(timeout=1.0)
            if result:
                records.append(result.value())
    print(f"Training on {len(records)} records...")
    detector.train(records)
    print(f"Training done. Threshold: {detector.threshold:.4f}")
else:
    detector.load()
    print("Model loaded.")

# === LIVE INFERENCE ===
with app.get_producer() as producer:
    for msg in app.dataframe(input_topic):
        record = msg.value()
        result = detector.predict(record)
        if result and result[0]:
            anomaly = record.copy()
            anomaly["anomaly_score"] = float(result[1])
            anomaly["detector"] = "lstm_ae"
            producer.produce(
                topic=OUTPUT_TOPIC,
                key=record.get("srcip", "unknown"),
                value=anomaly
            )
            print(f"ANOMALY → {record['srcip']} | score={result[1]:.3f}")
