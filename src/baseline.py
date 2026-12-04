"""
Our own baseline detectors, written from scratch with NumPy.   Owner: Bahodirjon

Idea: learn the owner's "average typing" (the mean of each timing feature).
A new login is scored by how far it is from that average.
Far away = probably not the owner.

Three versions (each one is a row in our comparison table):
  Euclidean         : straight-line distance
  Manhattan         : sum of absolute differences
  Manhattan scaled  : like Manhattan, but each feature is divided by how much the
                      owner normally varies on it, so very "wobbly" keys count less
"""
import numpy as np


class EuclideanDetector:
    def fit(self, X):
        self.mean = X.mean(axis=0)
        return self

    def score(self, X):
        return np.sqrt(((X - self.mean) ** 2).sum(axis=1))


class ManhattanDetector:
    def fit(self, X):
        self.mean = X.mean(axis=0)
        return self

    def score(self, X):
        return np.abs(X - self.mean).sum(axis=1)


class ManhattanScaledDetector:
    def fit(self, X):
        self.mean = X.mean(axis=0)
        self.spread = np.abs(X - self.mean).mean(axis=0) + 1e-9   # mean absolute deviation
        return self

    def score(self, X):
        return (np.abs(X - self.mean) / self.spread).sum(axis=1)


if __name__ == "__main__":
    import os, sys
    sys.path.insert(0, os.path.dirname(__file__))
    import pandas as pd
    from features import load_cmu
    from evaluate import evaluate

    X, subjects = load_cmu()
    rows = []
    for name, cls in [("Euclidean (own)", EuclideanDetector),
                      ("Manhattan (own)", ManhattanDetector),
                      ("Manhattan scaled (own)", ManhattanScaledDetector)]:
        mean_eer, std_eer, _ = evaluate(cls, X, subjects)
        rows.append({"model": name, "data": "CMU", "EER": round(mean_eer, 3), "EER_std": round(std_eer, 3)})
        print(f"{name:25s} EER = {mean_eer:.3f}  (±{std_eer:.3f})")

    os.makedirs("results", exist_ok=True)
    pd.DataFrame(rows).to_csv("results/baseline_cmu.csv", index=False)
    print("\nSaved: results/baseline_cmu.csv")
