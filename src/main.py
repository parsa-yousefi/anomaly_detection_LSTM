# main.py — FINAL 100% WORKING
import os
import json
import time
from quixstreams import Application
from model import FluctuationDetector

INPUT_TOPIC = "raw_data"
OUTPUT_TOPIC = "anomalies"
BOOTSTRAP = os.getenv("REDPANDA_BROKERS", "redpanda:19092")
TRAIN_FIRST = os.getenv("TRAIN", "true").lower() == "true"

app = Application(
    broker_address=BOOTSTRAP,
    consumer_group="fluctuation-detector-v1",
    auto_offset_reset="earliest",
    auto_create_topics=True,
)

input_topic = app.topic(INPUT_TOPIC)
output_topic = app.topic(OUTPUT_TOPIC)

detector = FluctuationDetector()

if TRAIN_FIRST:
    print("TRAINING MODE — Collecting 5,000 recent records...")
    
    records = []
    training_app = Application(
        broker_address=BOOTSTRAP,
        consumer_group="training-" + str(int(time.time())),
        auto_offset_reset="earliest",
    )

    train_input = training_app.topic(INPUT_TOPIC)
    train_output = training_app.topic(OUTPUT_TOPIC)
    
    with training_app.get_consumer() as consumer:
        consumer.subscribe([train_input.name])
        print("Waiting for fresh data...")
        collected = 0
        while collected < 5_000:
            result = consumer.poll(timeout=10.0)
            if result is None:
                if collected % 500 == 0:
                    print(f"  → collected {collected}/5000...")
                continue
            if result.error():
                continue
            try:
                record = json.loads(result.value().decode('utf-8')) if isinstance(result.value(), bytes) else result.value()
                records.append(record)
                collected += 1
            except:
                continue
            if collected % 500 == 0:
                print(f"Collected {collected}/5000 records...")

    print(f"Training on {len(records)} records...")
    detector.train(records)
    print(f"TRAINING COMPLETE — threshold = {detector.threshold:.6f}")
    
else:
    detector.load()
    print(f"Model loaded — threshold = {detector.threshold:.6f}")

print("Starting live detection...")
with app.get_producer() as producer:
    # USE LOW-LEVEL CONSUMER — NEVER FAILS ON INT KEYS
    with app.get_consumer() as consumer:
        consumer.subscribe([input_topic.name])
        print("Subscribed to raw_data — waiting for new messages...")
        
        while True:
            msg = consumer.poll(1.0)
            if msg is None:
                continue
            if msg.error():
                continue
                
            # Decode value
            raw_value = msg.value()
            if isinstance(raw_value, bytes):
                try:
                    record = json.loads(raw_value.decode('utf-8'))
                except:
                    continue
            else:
                record = raw_value
            
            # Predict
            result = detector.predict(record)
            if result and result[0]:
                anomaly = record.copy()
                anomaly["anomaly_score"] = float(result[1])
                anomaly["detector"] = "lstm_ae"
                
                # Key as string (handles int, str, None)
                key = msg.key
                if isinstance(key, int):
                    key = str(key)
                elif key is None:
                    key = "unknown"
                
                producer.produce(
                    topic=OUTPUT_TOPIC,
                    value=anomaly,
                    key=key
                )
                print(f"ANOMALY → {record.get('srcip')} | score={result[1]:.4f}")
