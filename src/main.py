# main.py — FINAL 100% WORKING
import os
import json
import time
from quixstreams import Application
from model import FluctuationDetector
from config import TRAIN, INPUT_TOPIC, OUTPUT_TOPIC, BROKERS, OUTPUT_KEEP_COLS

BOOTSTRAP = BROKERS
TRAIN_FIRST = TRAIN

app = Application(
    broker_address=BOOTSTRAP,
    consumer_group="fluctuation-detector-v1",
    auto_offset_reset="earliest",
    auto_create_topics=True,
)

input_topic = app.topic(INPUT_TOPIC)
output_topic = app.topic(OUTPUT_TOPIC, value_serializer="json")

detector = FluctuationDetector()

NUM_COLS = ['duration', 'sentpkt', 'rcvdpkt', 'sent_mega_byte', 'rcvd_mega_byte']

def convert_to_float(record):
    for col in NUM_COLS:
        val = record.get(col)
        if val is None or val == "" or str(val).lower() in ["null", "n/a", "none"]:
            record[col] = 0.0
        else:
            try:
                record[col] = float(str(val))
            except Exception as e:
                print(e)
    return record

if TRAIN_FIRST:
    print("TRAINING MODE — Collecting 5,000 recent records...")
    
    records = []
    training_app = Application(
        broker_address=BOOTSTRAP,
        consumer_group="training-" + str(int(time.time())),
        auto_offset_reset="earliest",
    )

    train_input = training_app.topic(INPUT_TOPIC)
    train_output = training_app.topic(OUTPUT_TOPIC, value_serializer="json")
    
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
    with app.get_consumer() as consumer:
        consumer.subscribe([input_topic.name])
        print("LIVE DETECTION ACTIVE — monitoring raw_data topic")

        while True:
            msg = consumer.poll(1.0)
            if msg is None:
                continue
            if msg.error():
                continue

            # === THIS IS THE FINAL FIX ===
            value = msg.value()
            key = msg.key()

            # Handle deserialized value (dict) OR bytes
            if isinstance(value, dict):
                record = value
            elif isinstance(value, (bytes, bytearray)):
                try:
                    record = json.loads(value.decode('utf-8'))
                except:
                    continue
            else:
                continue  # skip invalid

            clean_record = {}

            for col in OUTPUT_KEEP_COLS:
                if col in record:
                    clean_record[col] = record[col]
            
            clean_record = convert_to_float(clean_record)

            # Predict
            result = detector.predict(record)
            if result and result[0]:
                anomaly = record.copy()
                anomaly["anomaly_score"] = float(result[1])
                anomaly["detector"] = "lstm_ae"

                # Safe key handling
                safe_key = "unknown"
                if key is not None:
                    if isinstance(key, (int, str)):
                        safe_key = str(key)
                    elif isinstance(key, (bytes, bytearray)):
                        try:
                            safe_key = key.decode('utf-8')
                        except:
                            safe_key = str(key)

                producer.produce(
                    topic=OUTPUT_TOPIC,
                    value=json.dumps(anomaly).encode('utf-8'),
                    key=safe_key
                )
                print(f"ANOMALY → {record.get('srcip', 'unknown')} | score={result[1]:.4f}")

