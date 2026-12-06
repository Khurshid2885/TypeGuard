"""
Our own neural network, written FROM SCRATCH with NumPy only.     Owner: Xurshid

Type: an AUTOENCODER.
The idea in plain words:
  The network gets one typing sample (31 timings), squeezes it through a small
  "bottleneck" of only 4 numbers, and must rebuild the original 31 timings.
  We train it ONLY on the owner's typing, so it gets good at rebuilding the
  owner's rhythm and bad at rebuilding anyone else's.
  Score of a login = rebuild error. Big error = "this doesn't type like the owner".

Network:  31 -> 16 -> 4 -> 16 -> 31   (ReLU after the hidden layers; bottleneck size chosen by experiment)
Training: mean squared error, gradients computed by hand (backpropagation),
          Adam optimizer, all written below - no deep-learning library.
"""
import os, sys
sys.path.insert(0, os.path.dirname(__file__))
import numpy as np
import pandas as pd
from evaluate import evaluate
from features import load_cmu

SIZES = [None, 16, 4, 16, None]     # bottleneck 4 chosen by experiment (src/experiments.py)


def relu(x):
    return np.maximum(x, 0)


class AutoencoderDetector:
    def __init__(self, epochs=400, lr=0.005, seed=0):
        self.epochs, self.lr, self.seed = epochs, lr, seed

    # ---------- the network ----------
    def _forward(self, X):
        """Run X through all layers. Keep every layer's output for backpropagation."""
        outs = [X]
        for i, (W, b) in enumerate(zip(self.W, self.b)):
            z = outs[-1] @ W + b
            last = i == len(self.W) - 1
            outs.append(z if last else relu(z))   # no ReLU on the output layer
        return outs

    def _backward(self, outs, X):
        """Backpropagation: how much each weight contributed to the rebuild error."""
        n = len(X)
        grad = 2 * (outs[-1] - X) / (n * X.shape[1])          # d(MSE)/d(output)
        gW, gb = [], []
        for i in reversed(range(len(self.W))):
            gW.insert(0, outs[i].T @ grad)
            gb.insert(0, grad.sum(axis=0))
            if i > 0:
                grad = (grad @ self.W[i].T) * (outs[i] > 0)    # through the ReLU
        return gW, gb

    # ---------- training ----------
    def fit(self, X):
        X = np.asarray(X, dtype=float)
        self.mean, self.std = X.mean(axis=0), X.std(axis=0) + 1e-6
        Xs = (X - self.mean) / self.std                        # same scale for every feature
        rng = np.random.default_rng(self.seed)
        sizes = [X.shape[1]] + SIZES[1:-1] + [X.shape[1]]
        self.W = [rng.normal(0, np.sqrt(2 / a), (a, b)) for a, b in zip(sizes[:-1], sizes[1:])]
        self.b = [np.zeros(b) for b in sizes[1:]]
        params = self.W + self.b
        m = [np.zeros_like(p) for p in params]
        v = [np.zeros_like(p) for p in params]
        b1, b2, eps, wd = 0.9, 0.999, 1e-8, 1e-4
        for t in range(1, self.epochs + 1):                    # Adam optimizer
            gW, gb = self._backward(self._forward(Xs), Xs)
            grads = [g + wd * w for g, w in zip(gW, self.W)] + gb
            for k, (p, g) in enumerate(zip(params, grads)):
                m[k] = b1 * m[k] + (1 - b1) * g
                v[k] = b2 * v[k] + (1 - b2) * g * g
                p -= self.lr * (m[k] / (1 - b1 ** t)) / (np.sqrt(v[k] / (1 - b2 ** t)) + eps)
        return self

    def score(self, X):
        Xs = (np.asarray(X, dtype=float) - self.mean) / self.std
        return ((self._forward(Xs)[-1] - Xs) ** 2).mean(axis=1)


def datasets():
    X, s = load_cmu()
    yield "CMU", X, s, 200
    for block, n_train in [("latin", 15), ("cyrillic", 10)]:
        path = f"data/processed/own_{block}.csv"
        if os.path.exists(path):
            df = pd.read_csv(path)
            yield f"own_{block}", df.drop(columns=["subject", "rep"]), df["subject"], n_train


if __name__ == "__main__":
    rows = []
    for name, X, subjects, n_train in datasets():
        m, sd, _ = evaluate(AutoencoderDetector, X, subjects, n_train=n_train)
        rows.append({"model": "Autoencoder NN (own, NumPy)", "data": name, "EER": round(m, 3), "EER_std": round(sd, 3)})
        print(f"{name:13s} Autoencoder NN (own)  EER = {m:.3f}  (±{sd:.3f})")
    os.makedirs("results", exist_ok=True)
    pd.DataFrame(rows).to_csv("results/neural_net.csv", index=False)
    print("\nSaved: results/neural_net.csv")
