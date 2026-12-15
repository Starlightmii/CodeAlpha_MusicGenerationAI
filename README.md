# CodeAlpha Task 3 — Music Generation with AI

A deep-learning music generator: an **LSTM neural network implemented from
scratch in NumPy** (manual forward pass + backpropagation through time, Adam
optimiser) learns note patterns from folk/classical melodies and generates a
new melody, saved as both a **MIDI file** and playable **WAV audio**.

No TensorFlow/PyTorch needed — the only dependency is NumPy.

## How it works

```
data/melodies.json ──► preprocess.py ──► train.py ──► output/model.npz
 (MIDI note numbers)   (note sequences)   (LSTM)           │
                                                           ▼
                              generate.py ──► output/generated.mid
                                          └─► output/generated.wav
```

1. **Collect MIDI music data** — `data/melodies.json` contains 10
   public-domain folk/classical melodies (Twinkle Twinkle, Ode to Joy, Mary
   Had a Little Lamb, Lightly Row, …) encoded as MIDI note numbers
   (60 = middle C, 62 = D, 64 = E, …, 0 = rest), one quarter-note step each —
   the same representation you get by extracting notes from MIDI files.
   394 notes total, vocabulary of 12 tokens.
2. **Preprocess into note sequences** — `preprocess.py` builds a token
   vocabulary and sliding windows: 16 notes in → predict the next note
   (234 training sequences).
3. **Deep learning model (LSTM)** — `model.py`:
   `Embedding(12, 32) → LSTM(32, 64) → Linear(64, 12)`.
   The LSTM cell (input/forget/output gates + cell state), its BPTT
   backward pass, gradient clipping and the Adam optimiser are all written
   by hand in NumPy. Correctness is verified by a numerical gradient-check
   test (`tests/test_music.py::test_lstm_gradient`).
4. **Train** — `train.py`, cross-entropy loss on next-note prediction,
   mini-batches of 64.
5. **Generate** — `generate.py` seeds the model with the first phrase of a
   dataset melody and samples 64 new notes one at a time with temperature
   sampling (temperature 0.9).
6. **Convert to MIDI + audio** — `midi_utils.py` contains a from-scratch
   Standard MIDI File writer (Format 0, `MThd` header, tempo + piano
   program events, variable-length delta times) and a WAV synthesiser
   (sine + 2nd/3rd harmonics with decay envelope, 22 050 Hz, 16-bit mono).

## Training results (actual run)

```
Dataset: 10 melodies, 394 notes, vocab=12 tokens
Training sequences: 234 (seq_len=16)
epoch    1/150  loss 2.3493
epoch   50/150  loss 0.2032
epoch  100/150  loss 0.0592
epoch  150/150  loss 0.0113
Done in 37.1s. Loss 2.3493 -> 0.0113
```

Full per-epoch history: `output/loss_history.json`. Trained weights:
`output/model.npz`.

## Generated output (included)

Seed phrase: first 16 notes of *Mary Had a Little Lamb*.
Generated 64 notes (MIDI numbers):

```
[64, 62, 60, 62, 64, 64, 64, 64, 62, 62, 64, 62, 60, 0, 0, 0,
 64, 64, 64, 67, 67, 65, 65, 64, 62, 62, 60, 62, 0, 0, 0, 0,
 64, 64, 67, 67, 65, 64, 64, 62, 60, 64, 67, 67, 0, 0, 0, 0,
 64, 62, 62, 62, 62, 62, 62, 60, 64, 64, 65, 65, 65, 64, 64, 60]
```

- `output/generated.mid` — 516 bytes, verified `MThd` header, opens in any
  MIDI player / DAW.
- `output/generated.wav` — 22.4 seconds, 22 050 Hz mono, verified with
  Python's `wave` module. Just press play.

## How to run

```bash
pip install -r requirements.txt
python3 train.py                 # ~40 s on CPU, saves output/model.npz
python3 generate.py              # writes output/generated.mid + .wav
python3 generate.py --length 96 --temperature 1.1 --seed-melody 1
python3 tests/test_music.py      # 7 tests: dataset, preprocessing, MIDI, WAV, gradients
```

## Project structure

```
CodeAlpha_MusicGenerationAI/
├── data/melodies.json      # MIDI-note dataset (10 melodies)
├── preprocess.py           # vocab + sliding-window sequences
├── model.py                # LSTM from scratch (NumPy) + Adam
├── midi_utils.py           # MIDI file writer + WAV synthesis
├── train.py                # training script
├── generate.py             # generation script
├── output/
│   ├── model.npz           # trained weights
│   ├── loss_history.json   # per-epoch loss
│   ├── generated.mid       # generated melody (MIDI)
│   └── generated.wav       # generated melody (audio, 22.4 s)
├── tests/test_music.py
└── requirements.txt        # numpy
```

## Notes / limitations

- The dataset is intentionally small (10 short melodies) so training finishes
  in under a minute on CPU; with more MIDI files the same code scales by
  adding melodies to `data/melodies.json`.
- Notes are monophonic quarter-note steps (no chords/durations) — a standard
  simplification for LSTM melody generation.
- Lower temperature (0.7) reproduces learned tunes more closely; higher
  temperature (1.1+) is more random.

---

**Author:** Pankaj Bagariya (a.k.a. **Starlight**) · [github.com/starlightmii](https://github.com/starlightmii)
