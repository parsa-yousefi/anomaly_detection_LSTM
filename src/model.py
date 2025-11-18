# model.py — FINAL WORKING VERSION
import numpy as np
import tensorflow as tf
from sklearn.preprocessing import StandardScaler
from collections import deque
import pickle
import os
import warnings

warnings.filterwarnings("ignore", message="X does not have valid feature names")


SEQ_LEN = 12
CAT_COLS = ['service', 'srcintf', 'dstintf']
NUM_COLS = ['duration', 'sentpkt', 'rcvdpkt', 'sent_mega_byte', 'rcvd_mega_byte']  # ONLY 5

class FluctuationDetector:
    def __init__(self, artifacts_dir="artifacts"):
        self.artifacts_dir = artifacts_dir
        self.vocab = {}
        self.embed_dims = {}
        self.scaler = None
        self.model = None
        self.threshold = 0.0
        self.buffers = {}

    def build_vocab_and_scaler(self, records):
        import pandas as pd
        df = pd.DataFrame(records)
        print("Columns in data:", list(df.columns))

        # Categorical
        for col in CAT_COLS:
            if col not in df.columns:
                df[col] = 'unknown'
            uniq = df[col].astype(str).unique()
            self.vocab[col] = {v: i+1 for i, v in enumerate(uniq)}
            self.vocab[col]['<UNK>'] = 0

        # Numeric — force float
        for col in NUM_COLS:
            if col not in df.columns:
                df[col] = 0.0
            df[col] = pd.to_numeric(df[col], errors='coerce').fillna(0.0)

        # RE-CREATE SCALER FRESH
        self.scaler = StandardScaler()
        self.scaler.fit(df[NUM_COLS])
        print(f"Scaler fitted on {len(NUM_COLS)} columns: {NUM_COLS}")

        # Calculate embed dims
        for col in CAT_COLS:
            n = len(self.vocab[col])
            self.embed_dims[col] = min(50, max(8, int(np.log2(n or 1))))
            print(f"Embedding {col}: {self.embed_dims[col]} dim, {n} unique")

    def build_model(self):
        # Re-calculate embed_dims if missing
        for col in CAT_COLS:
            if col not in self.embed_dims:
                n = len(self.vocab[col])
                self.embed_dims[col] = min(50, max(8, int(np.log2(n or 1))))

        service_in = tf.keras.Input(shape=(SEQ_LEN,), dtype='int32', name='input_service')
        srcintf_in = tf.keras.Input(shape=(SEQ_LEN,), dtype='int32', name='input_srcintf')
        dstintf_in = tf.keras.Input(shape=(SEQ_LEN,), dtype='int32', name='input_dstintf')
        num_in     = tf.keras.Input(shape=(SEQ_LEN, len(NUM_COLS)), name='input_numeric')

        # Embeddings
        embs = [
            tf.keras.layers.Embedding(len(self.vocab['service']), self.embed_dims['service'], mask_zero=True)(service_in),
            tf.keras.layers.Embedding(len(self.vocab['srcintf']), self.embed_dims['srcintf'], mask_zero=True)(srcintf_in),
            tf.keras.layers.Embedding(len(self.vocab['dstintf']), self.embed_dims['dstintf'], mask_zero=True)(dstintf_in),
        ]
        x = tf.keras.layers.Concatenate()([*embs, num_in])

        # Encoder-Decoder
        enc = tf.keras.layers.LSTM(64, return_state=True)(x)
        dec = tf.keras.layers.RepeatVector(SEQ_LEN)(enc[0])
        dec = tf.keras.layers.LSTM(64, return_sequences=True)(dec, initial_state=enc[1:])

        # CRITICAL: ONLY RECONSTRUCT THE NUMERIC PART (5 dims)
        out = tf.keras.layers.TimeDistributed(tf.keras.layers.Dense(len(NUM_COLS)))(dec)

        self.model = tf.keras.Model(inputs=[service_in, srcintf_in, dstintf_in, num_in], outputs=out)
        self.model.compile('adam', 'mse')
        print(f"Model output shape: {self.model.output_shape} → ONLY NUMERIC (5 dims)")


    def train(self, records):
        self.build_vocab_and_scaler(records)
        self.build_model()

        print("Training LSTM autoencoder...")
        for i, (batch_x, batch_y) in enumerate(self._window_gen(records)):
            self.model.fit(batch_x, batch_y, verbose=0, epochs=1)
            if i % 100 == 0:
                print(f"  → batch {i}")

        # Threshold
        errors = []
        for batch_x, batch_y in self._window_gen(records):
            pred = self.model.predict(batch_x, verbose=0)
            errors.append(np.mean(np.abs(batch_y - pred)))
        self.threshold = np.percentile(errors, 99.9)  # top 0.1% = anomaly
        print(f"Threshold set to {self.threshold:.6f}")

        # SAVE ONLY WEIGHTS + ARTIFACTS
        os.makedirs(self.artifacts_dir, exist_ok=True)
        self.model.save_weights(f"{self.artifacts_dir}/model_weights.weights.h5")
        with open(f"{self.artifacts_dir}/artifacts.pkl", 'wb') as f:
            pickle.dump((self.vocab, self.embed_dims, self.scaler, self.threshold), f)
        print("Model weights + artifacts saved")

    def load(self):
# === STEP 1: FIRST load vocab and scaler ===
        with open(f"{self.artifacts_dir}/artifacts.pkl", 'rb') as f:
            self.vocab, self.embed_dims, self.scaler, self.threshold = pickle.load(f)
        
        print(f"Artifacts loaded — vocab size: {len(self.vocab.get('service', {}))} services")
        
        # === STEP 2: NOW build model (vocab exists!) ===
        self.build_model()
        self.model.load_weights(f"{self.artifacts_dir}/model_weights.weights.h5")
        
        print(f"Model loaded — threshold = {self.threshold:.3f}")
    def _window_gen(self, records):
        import pandas as pd
        df = pd.DataFrame(records).sort_values('window_start')
        Xc = {c: [] for c in CAT_COLS}
        Xn = []

        for _, r in df.iterrows():
            for c in CAT_COLS:
                Xc[c].append(self.vocab[c].get(str(r.get(c, 'unknown')), 0))
            num_vec = [float(r.get(col, 0)) for col in NUM_COLS]
            Xn.append(self.scaler.transform([num_vec])[0])

            if len(Xn) == SEQ_LEN:
                yield [
                    np.array([Xc['service']]),
                    np.array([Xc['srcintf']]),
                    np.array([Xc['dstintf']]),
                    np.array([Xn])
                ], np.array([Xn])   # ← TARGET = ONLY NUMERIC (5 dims)

                for c in CAT_COLS: Xc[c].pop(0)
                Xn.pop(0)


    def predict(self, record):
        key = record.get('srcip', 'global')
        if key not in self.buffers:
            self.buffers[key] = {c: deque(maxlen=SEQ_LEN) for c in CAT_COLS}
            self.buffers[key]['num'] = deque(maxlen=SEQ_LEN)

        buf = self.buffers[key]
        for c in CAT_COLS:
            buf[c].append(self.vocab[c].get(str(record.get(c, 'unknown')), 0))
        num_vec = self.scaler.transform([[float(record.get(col, 0)) for col in NUM_COLS]])[0]
        buf['num'].append(num_vec)

        if len(buf['num']) < SEQ_LEN:
            return None

        model_in = [
            np.array([list(buf['service'])]),
            np.array([list(buf['srcintf'])]),
            np.array([list(buf['dstintf'])]),
            np.array([list(buf['num'])])
        ]
        pred = self.model.predict(model_in, verbose=0)
        error = np.mean(np.abs(model_in[3] - pred))
        return error > self.threshold, error
