# model.py
import numpy as np
import tensorflow as tf
from sklearn.preprocessing import StandardScaler
import pickle
import os
from collections import deque

# === CONFIG ===
SEQ_LEN = 12
CAT_COLS = ['service', 'srcintf', 'dstintf']
NUM_COLS = ['duration', 'sentpkt', 'rcvdpkt',
            'sent_mega_byte', 'rcvd_mega_byte',
            'sent_pps', 'rcvd_pps', 'sent_thr_kbps', 'rcvd_thr_kbps']

class FluctuationDetector:
    def __init__(self, artifacts_dir="artifacts"):
        self.artifacts_dir = artifacts_dir
        self.vocab = {}
        self.embed_dims = {}
        self.scaler = StandardScaler()
        self.model = None
        self.threshold = 0.0
        self.buffers = {}  # srcip -> window

    def build_vocab_and_scaler(self, records):
        import pandas as pd
        df = pd.DataFrame(records)
        for col in CAT_COLS:
            uniq = df[col].astype(str).unique()
            self.vocab[col] = {v: i+1 for i, v in enumerate(uniq)}
            self.vocab[col]['<UNK>'] = 0
            n = len(self.vocab[col])
            self.embed_dims[col] = min(50, max(8, int(np.log2(n or 1))))
        self.scaler.fit(df[NUM_COLS])
        self._save_artifacts()

    def build_model(self):
        cat_inputs = {c: tf.keras.Input(shape=(SEQ_LEN,), dtype='int32') for c in CAT_COLS}
        num_input = tf.keras.Input(shape=(SEQ_LEN, len(NUM_COLS)))

        embs = [
            tf.keras.layers.Embedding(len(self.vocab[c]), self.embed_dims[c], mask_zero=True)(cat_inputs[c])
            for c in CAT_COLS
        ]
        x = tf.keras.layers.Concatenate()([*embs, num_input])
        enc = tf.keras.layers.LSTM(64, return_state=True)(x)
        dec = tf.keras.layers.RepeatVector(SEQ_LEN)(enc[0])
        dec = tf.keras.layers.LSTM(64, return_sequences=True)(dec, initial_state=enc[1:])
        out = tf.keras.layers.TimeDistributed(tf.keras.layers.Dense(x.shape[-1]))(dec)

        self.model = tf.keras.Model([*cat_inputs.values(), num_input], out)
        self.model.compile('adam', 'mse')

    def train(self, records, epochs=10):
        self.build_vocab_and_scaler(records)
        self.build_model()
        for _ in range(epochs):
            for x in self._window_gen(records):
                self.model.fit(x[0], x[1], verbose=0, epochs=1)
        self._set_threshold(records)
        self.model.save(f"{self.artifacts_dir}/model.h5")
        self._save_artifacts()

    def _window_gen(self, records):
        import pandas as pd
        df = pd.DataFrame(records).sort_values('window_start')
        Xc, Xn = {c: [] for c in CAT_COLS}, []
        for _, r in df.iterrows():
            for c in CAT_COLS: Xc[c].append(self.vocab[c].get(str(r[c]), 0))
            Xn.append(self.scaler.transform([[r[col] for col in NUM_COLS]])[0])
            if len(Xn) == SEQ_LEN:
                yield (
                    {f'in_{c}': np.array([Xc[c]]) for c in CAT_COLS},
                    np.array([Xn])
                )
                for c in CAT_COLS: Xc[c].pop(0)
                Xn.pop(0)

    def _set_threshold(self, records):
        errors = []
        for x in self._window_gen(records):
            pred = self.model.predict(x[0], verbose=0)
            errors.append(np.mean(np.abs(x[1] - pred)))
        median = np.median(errors)
        mad = np.median(np.abs(errors - median))
        self.threshold = median + 6 * mad

    def _save_artifacts(self):
        os.makedirs(self.artifacts_dir, exist_ok=True)
        with open(f"{self.artifacts_dir}/scaler.pkl", 'wb') as f:
            pickle.dump(self.scaler, f)
        with open(f"{self.artifacts_dir}/vocab.pkl", 'wb') as f:
            pickle.dump(self.vocab, f)
        with open(f"{self.artifacts_dir}/threshold.txt", 'w') as f:
            f.write(str(self.threshold))

    def load(self):
        self.scaler = pickle.load(open(f"{self.artifacts_dir}/scaler.pkl", 'rb'))
        self.vocab = pickle.load(open(f"{self.artifacts_dir}/vocab.pkl", 'rb'))
        self.model = tf.keras.models.load_model(f"{self.artifacts_dir}/model.h5")
        self.threshold = float(open(f"{self.artifacts_dir}/threshold.txt").read())

    def predict(self, record):
        key = record.get('srcip', 'global')
        if key not in self.buffers:
            self.buffers[key] = {c: deque(maxlen=SEQ_LEN) for c in CAT_COLS}
            self.buffers[key]['num'] = deque(maxlen=SEQ_LEN)

        buf = self.buffers[key]
        for c in CAT_COLS:
            buf[c].append(self.vocab[c].get(str(record.get(c)), 0))
        num_vec = self.scaler.transform([[record.get(col, 0) for col in NUM_COLS]])[0]
        buf['num'].append(num_vec)

        if len(buf['num']) < SEQ_LEN:
            return None

        model_in = {f'in_{c}': np.array([list(buf[c])]) for c in CAT_COLS}
        model_in['in_num'] = np.array([list(buf['num'])])
        pred = self.model.predict(model_in, verbose=0)
        error = np.mean(np.abs(model_in['in_num'] - pred))
        return error > self.threshold, error
