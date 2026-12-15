"""Tests: MIDI writer, WAV synth, preprocessing, LSTM gradients.
Run: python3 -m pytest tests/ -q   (or: python3 tests/test_music.py)"""
import os, sys, wave
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np
from preprocess import load_melodies, build_vocab, make_sequences
from midi_utils import write_midi, synthesize_wav, _vlq
from model import LSTMNoteModel

def test_dataset():
    melodies = load_melodies()
    assert len(melodies) >= 8
    for m in melodies:
        assert all(0 <= n <= 127 for n in m["notes"])

def test_preprocessing():
    melodies = load_melodies()
    tokens, t2i, i2t = build_vocab(melodies)
    X, y = make_sequences(melodies, t2i, seq_len=16)
    assert X.shape[1] == 16 and len(X) == len(y) and len(X) > 100
    assert X.min() >= 0 and X.max() < len(tokens)

def test_vlq():
    assert _vlq(0) == b"\x00"
    assert _vlq(127) == b"\x7f"
    assert _vlq(128) == b"\x81\x00"
    assert _vlq(480) == b"\x83\x60"

def test_midi_writer(tmp_path=None):
    path = "/tmp/test_out.mid"
    write_midi([60, 64, 67, 0, 72], path)
    data = open(path, "rb").read()
    assert data[:4] == b"MThd"          # MIDI header magic
    assert b"MTrk" in data
    assert bytes([0x90, 60]) in data    # note-on C4 present

def test_wav_synth():
    path = "/tmp/test_out.wav"
    dur = synthesize_wav([60, 64, 67, 72], path)
    with wave.open(path) as w:
        assert w.getnchannels() == 1 and w.getframerate() == 22050
        assert w.getnframes() > 0
    assert 1.3 < dur < 1.5              # 4 notes x 0.35s

def test_lstm_gradient():
    """Analytic BPTT gradient must match numeric gradient."""
    rng = np.random.default_rng(0)
    m = LSTMNoteModel(vocab_size=8, emb_dim=4, hidden_dim=5, seed=1)
    X = rng.integers(0, 8, size=(3, 4)); y = rng.integers(0, 8, size=3)
    _, grads = m.loss_and_grads(X, y)
    for k in ["Wx", "Wh", "Wy"]:
        idx = (0, 0); orig = m.params[k][idx]; eps = 1e-5
        m.params[k][idx] = orig + eps; lp, _ = m.loss_and_grads(X, y)
        m.params[k][idx] = orig - eps; lm, _ = m.loss_and_grads(X, y)
        m.params[k][idx] = orig
        assert abs(grads[k][idx] - (lp - lm) / (2 * eps)) < 1e-6

def test_generation_shape():
    m = LSTMNoteModel(vocab_size=10, emb_dim=8, hidden_dim=16)
    out = m.generate([1, 2, 3], length=20)
    assert len(out) == 20 and all(0 <= i < 10 for i in out)


import unittest

class TestMusicGeneration(unittest.TestCase):
    def test_dataset(self): test_dataset()
    def test_preprocessing(self): test_preprocessing()
    def test_vlq(self): test_vlq()
    def test_midi_writer(self): test_midi_writer()
    def test_wav_synth(self): test_wav_synth()
    def test_lstm_gradient(self): test_lstm_gradient()
    def test_generation_shape(self): test_generation_shape()

if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_"):
            fn(); print(f"PASS {name}")
    print("All tests passed.")
