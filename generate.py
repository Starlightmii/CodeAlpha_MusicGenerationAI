"""Generate a new melody -> output/generated.mid + output/generated.wav
Usage: python3 generate.py [--length 64] [--temperature 0.9] [--seed-melody 0]"""
import argparse, os
import numpy as np
from preprocess import load_melodies, build_vocab
from model import LSTMNoteModel
from midi_utils import write_midi, synthesize_wav

BASE = os.path.dirname(os.path.abspath(__file__))

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--length", type=int, default=64)
    ap.add_argument("--temperature", type=float, default=0.9)
    ap.add_argument("--seed-melody", type=int, default=2,
                    help="index of dataset melody used as the seed phrase")
    args = ap.parse_args()

    melodies = load_melodies()
    tokens, token_to_id, id_to_token = build_vocab(melodies)
    model = LSTMNoteModel.load(os.path.join(BASE, "output", "model.npz"))

    seed_notes = melodies[args.seed_melody]["notes"][:16]
    seed_ids = [token_to_id[n] for n in seed_notes]
    print(f"Seed ({melodies[args.seed_melody]['name']}): {seed_notes}")

    gen_ids = model.generate(seed_ids, length=args.length,
                             temperature=args.temperature)
    gen_notes = [id_to_token[i] for i in gen_ids]
    print(f"Generated {len(gen_notes)} notes: {gen_notes}")

    os.makedirs(os.path.join(BASE, "output"), exist_ok=True)
    mid = os.path.join(BASE, "output", "generated.mid")
    wav = os.path.join(BASE, "output", "generated.wav")
    write_midi(gen_notes, mid)
    dur = synthesize_wav(gen_notes, wav)
    print(f"Wrote {mid} ({os.path.getsize(mid)} bytes)")
    print(f"Wrote {wav} ({os.path.getsize(wav)} bytes, {dur:.1f}s audio)")

if __name__ == "__main__":
    main()
