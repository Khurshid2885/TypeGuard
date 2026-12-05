"""
Run our own baseline detectors on OUR collected data.        Owner: Bahodirjon

Run src/prepare_own_data.py first. Same test rules as on CMU (src/evaluate.py),
scaled down because each person typed fewer times:
  Latin    (.tie5Roanl, 30 tries): train on first 15 clean tries, test on the rest
  Cyrillic (лимон5Каша, 20 tries): train on first 10 clean tries, test on the rest
  (= first half to learn the owner, second half to test, so every person
   keeps enough test tries even after cleaning)
  Impostors: first 5 tries of every other person
"""
import os, sys
sys.path.insert(0, os.path.dirname(__file__))
import pandas as pd
from baseline import EuclideanDetector, ManhattanDetector, ManhattanScaledDetector
from evaluate import evaluate

SETTINGS = [("latin", 15), ("cyrillic", 10)]
MODELS = [("Euclidean (own)", EuclideanDetector),
          ("Manhattan (own)", ManhattanDetector),
          ("Manhattan scaled (own)", ManhattanScaledDetector)]

if __name__ == "__main__":
    rows = []
    for block, n_train in SETTINGS:
        df = pd.read_csv(f"data/processed/own_{block}.csv")
        X, subjects = df.drop(columns=["subject", "rep"]), df["subject"]
        print(f"\n{block}: {subjects.nunique()} people, {len(df)} tries")
        for name, cls in MODELS:
            mean_eer, std_eer, _ = evaluate(cls, X, subjects, n_train=n_train, n_impostor=5)
            rows.append({"model": name, "data": f"own_{block}", "EER": round(mean_eer, 3), "EER_std": round(std_eer, 3)})
            print(f"  {name:25s} EER = {mean_eer:.3f}  (±{std_eer:.3f})")
    pd.DataFrame(rows).to_csv("results/baseline_own.csv", index=False)
    print("\nSaved: results/baseline_own.csv")
