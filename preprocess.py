"""Dataset loading and preprocessing: MIDI note numbers -> training sequences."""
import json, os
import numpy as np

DATA_PATH = os.path.join(os.path.dirname(__file__), "data", "melodies.json")

def load_melodies(path=DATA_PATH):
    with open(path) as f:
        data = json.load(f)
    return data["melodies"]

def build_vocab(melodies):
    """Vocabulary = sorted unique tokens (0=rest plus MIDI notes)."""
    tokens = sorted({n for m in melodies for n in m["notes"]})
    token_to_id = {t: i for i, t in enumerate(tokens)}
    id_to_token = {i: t for t, i in token_to_id.items()}
    return tokens, token_to_id, id_to_token

def make_sequences(melodies, token_to_id, seq_len=16):
    """Sliding windows: X = seq_len tokens, y = next token (next-note prediction)."""
    X, y = [], []
    for m in melodies:
        ids = [token_to_id[n] for n in m["notes"]]
        for i in range(len(ids) - seq_len):
            X.append(ids[i:i + seq_len])
            y.append(ids[i + seq_len])
    return np.array(X, dtype=np.int64), np.array(y, dtype=np.int64)
