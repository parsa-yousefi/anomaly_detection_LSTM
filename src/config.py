# src/config.py
import configparser
import os

def load_config():
    config = configparser.ConfigParser()
    paths = ['/app/config.ini', 'config.ini', '../config.ini', '../../config.ini']
    for p in paths:
        if os.path.exists(p):
            config.read(p)
            print(f"Config loaded from: {p}")
            return config
    raise FileNotFoundError("config.ini not found!")

config = load_config()

# General
TRAIN = config.getboolean('general', 'TRAIN', fallback=False)
DEBUG = config.getboolean('general', 'DEBUG', fallback=False)

# Kafka
BROKERS = config.get('kafka', 'BROKERS', fallback='redpanda:9092')
INPUT_TOPIC = config.get('kafka', 'INPUT_TOPIC', fallback='raw_data')
OUTPUT_TOPIC = config.get('kafka', 'OUTPUT_TOPIC', fallback='anomalies')

# Model
ARTIFACTS_DIR = config.get('model', 'ARTIFACTS_DIR', fallback='/app/artifacts')
THRESHOLD = config.getfloat('model', 'THRESHOLD', fallback=4.0)
DYNAMIC_PCT = config.getfloat('model', 'DYNAMIC_PERCENTILE', fallback=0.0)

# Features — THIS IS WHAT YOU ASKED FOR
NUM_COLS = [x.strip() for x in config.get('features', 'NUM_COLS').split(',')]
CAT_COLS = [x.strip() for x in config.get('features', 'CAT_COLS').split(',')]
SEQ_LEN = config.getint('features', 'SEQ_LEN', fallback=12)

print(f"NUM_COLS ({len(NUM_COLS)}): {NUM_COLS}")
print(f"CAT_COLS ({len(CAT_COLS)}): {CAT_COLS}")
print(f"SEQ_LEN: {SEQ_LEN}")
print(f"THRESHOLD from config: {THRESHOLD}")