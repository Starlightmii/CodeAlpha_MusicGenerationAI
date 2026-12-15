"""
Small LSTM language model over musical notes, implemented from scratch in NumPy.

Architecture:
    token id -> Embedding(vocab, emb_dim)
             -> LSTM(emb_dim, hidden_dim)   [manual forward + BPTT backward]
             -> Linear(hidden_dim, vocab)   [next-note logits]
Training: cross-entropy on the next note, Adam optimiser, mini-batches.
Only the final time-step hidden state is used for prediction (many-to-one),
which keeps BPTT short and exact for seq_len=16.
"""
import numpy as np

def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30, 30)))

class LSTMNoteModel:
    def __init__(self, vocab_size, emb_dim=32, hidden_dim=64, seed=42):
        rng = np.random.default_rng(seed)
        self.vocab, self.emb_dim, self.hidden = vocab_size, emb_dim, hidden_dim
        H, E, V = hidden_dim, emb_dim, vocab_size
        s = lambda *shape: rng.normal(0, np.sqrt(1.0 / shape[0]), size=shape)
        self.params = {
            "emb": rng.normal(0, 0.1, size=(V, E)),
            "Wx": s(E, 4 * H),          # input -> gates (i, f, o, g)
            "Wh": s(H, 4 * H),          # hidden -> gates
            "b": np.zeros(4 * H),
            "Wy": s(H, V),
            "by": np.zeros(V),
        }
        self.params["b"][H:2 * H] = 1.0  # forget-gate bias = 1 (standard trick)

    # ---------------- forward ----------------
    def forward(self, X):
        """X: (B, T) token ids -> (logits (B, V), cache)"""
        p, H = self.params, self.hidden
        B, T = X.shape
        h = np.zeros((B, H)); c = np.zeros((B, H))
        cache = []
        for t in range(T):
            x = p["emb"][X[:, t]]                       # (B, E)
            gates = x @ p["Wx"] + h @ p["Wh"] + p["b"]  # (B, 4H)
            i = sigmoid(gates[:, 0:H]); f = sigmoid(gates[:, H:2*H])
            o = sigmoid(gates[:, 2*H:3*H]); g = np.tanh(gates[:, 3*H:4*H])
            c_prev, h_prev = c, h
            c = f * c_prev + i * g
            tanh_c = np.tanh(c)
            h = o * tanh_c
            cache.append((X[:, t], x, h_prev, c_prev, i, f, o, g, c, tanh_c))
        logits = h @ p["Wy"] + p["by"]
        return logits, (cache, h)

    def loss_and_grads(self, X, y):
        p, H = self.params, self.hidden
        B, T = X.shape
        logits, (cache, h_last) = self.forward(X)
        z = logits - logits.max(axis=1, keepdims=True)
        probs = np.exp(z); probs /= probs.sum(axis=1, keepdims=True)
        loss = -np.log(probs[np.arange(B), y] + 1e-12).mean()

        dlogits = probs.copy()
        dlogits[np.arange(B), y] -= 1.0
        dlogits /= B
        grads = {k: np.zeros_like(v) for k, v in p.items()}
        grads["Wy"] = h_last.T @ dlogits
        grads["by"] = dlogits.sum(axis=0)
        dh = dlogits @ p["Wy"].T
        dc_next = np.zeros_like(dh)

        for t in reversed(range(T)):
            xt_id, x, h_prev, c_prev, i, f, o, g, c, tanh_c = cache[t]
            do = dh * tanh_c
            dc = dc_next + dh * o * (1 - tanh_c ** 2)
            di = dc * g
            df = dc * c_prev
            dg = dc * i
            dc_prev = dc * f
            dgates = np.concatenate([
                di * i * (1 - i), df * f * (1 - f),
                do * o * (1 - o), dg * (1 - g ** 2)], axis=1)   # (B, 4H)
            grads["Wx"] += x.T @ dgates
            grads["Wh"] += h_prev.T @ dgates
            grads["b"] += dgates.sum(axis=0)
            dx = dgates @ p["Wx"].T
            np.add.at(grads["emb"], xt_id, dx)
            dh = dgates @ p["Wh"].T
            dc_next = dc_prev
        # gradient clipping (global norm)
        norm = np.sqrt(sum((gr ** 2).sum() for gr in grads.values()))
        if norm > 5.0:
            for k in grads:
                grads[k] *= 5.0 / norm
        return loss, grads

    # ---------------- generation ----------------
    def predict_probs(self, seq_ids):
        logits, _ = self.forward(np.array([seq_ids]))
        z = logits[0] - logits[0].max()
        p = np.exp(z); return p / p.sum()

    def generate(self, seed_ids, length=64, temperature=0.8, rng=None):
        rng = rng or np.random.default_rng(7)
        seq = list(seed_ids); out = []
        for _ in range(length):
            probs = self.predict_probs(seq[-16:])
            probs = probs ** (1.0 / temperature); probs /= probs.sum()
            nxt = int(rng.choice(self.vocab, p=probs))
            out.append(nxt); seq.append(nxt)
        return out

    # ---------------- persistence ----------------
    def save(self, path):
        np.savez(path, vocab=self.vocab, emb_dim=self.emb_dim,
                 hidden=self.hidden, **self.params)

    @classmethod
    def load(cls, path):
        d = np.load(path)
        m = cls(int(d["vocab"]), int(d["emb_dim"]), int(d["hidden"]))
        for k in m.params:
            m.params[k] = d[k]
        return m

class Adam:
    def __init__(self, params, lr=0.005):
        self.m = {k: np.zeros_like(v) for k, v in params.items()}
        self.v = {k: np.zeros_like(v) for k, v in params.items()}
        self.lr, self.t = lr, 0
    def step(self, params, grads):
        self.t += 1
        for k in params:
            self.m[k] = 0.9 * self.m[k] + 0.1 * grads[k]
            self.v[k] = 0.999 * self.v[k] + 0.001 * grads[k] ** 2
            m_hat = self.m[k] / (1 - 0.9 ** self.t)
            v_hat = self.v[k] / (1 - 0.999 ** self.t)
            params[k] -= self.lr * m_hat / (np.sqrt(v_hat) + 1e-8)
