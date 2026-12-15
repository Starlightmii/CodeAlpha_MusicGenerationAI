"""Train the LSTM note model. Usage: python3 train.py [--epochs 150]"""
import argparse, json, os, time
import numpy as np
from preprocess import load_melodies, build_vocab, make_sequences
from model import LSTMNoteModel, Adam

BASE = os.path.dirname(os.path.abspath(__file__))

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=150)
    ap.add_argument("--seq-len", type=int, default=16)
    ap.add_argument("--hidden", type=int, default=64)
    ap.add_argument("--lr", type=float, default=0.005)
    args = ap.parse_args()

    melodies = load_melodies()
    tokens, token_to_id, _ = build_vocab(melodies)
    X, y = make_sequences(melodies, token_to_id, args.seq_len)
    total_notes = sum(len(m["notes"]) for m in melodies)
    print(f"Dataset: {len(melodies)} melodies, {total_notes} notes, "
          f"vocab={len(tokens)} tokens {tokens}")
    print(f"Training sequences: {len(X)} (seq_len={args.seq_len})")

    model = LSTMNoteModel(len(tokens), emb_dim=32, hidden_dim=args.hidden)
    opt = Adam(model.params, lr=args.lr)
    rng = np.random.default_rng(42)
    history, batch = [], 64
    t0 = time.time()
    for epoch in range(1, args.epochs + 1):
        order = rng.permutation(len(X))
        losses = []
        for i in range(0, len(X), batch):
            idx = order[i:i + batch]
            loss, grads = model.loss_and_grads(X[idx], y[idx])
            opt.step(model.params, grads)
            losses.append(loss * len(idx))
        epoch_loss = sum(losses) / len(X)
        history.append(round(float(epoch_loss), 4))
        if epoch == 1 or epoch % 50 == 0 or epoch == args.epochs:
            print(f"epoch {epoch:4d}/{args.epochs}  loss {epoch_loss:.4f}")

    os.makedirs(os.path.join(BASE, "output"), exist_ok=True)
    model.save(os.path.join(BASE, "output", "model.npz"))
    with open(os.path.join(BASE, "output", "loss_history.json"), "w") as f:
        json.dump({"epochs": args.epochs, "seq_len": args.seq_len,
                   "hidden": args.hidden, "vocab_tokens": tokens,
                   "loss": history}, f, indent=2)
    print(f"Done in {time.time()-t0:.1f}s. Loss {history[0]:.4f} -> {history[-1]:.4f}")
    print("Saved output/model.npz and output/loss_history.json")

if __name__ == "__main__":
    main()
