"""
Library models (ready-made, from scikit-learn) for comparison.      Owner: Azizbek

These are REUSED models: we did not write them, we use them from scikit-learn.
They go through the same test as our own models (src/evaluate.py), so the
comparison table is fair.

One-class models (learn ONLY from the owner, like our own baseline):
  - One-Class SVM     : draws a tight border around the owner's typing
  - Isolation Forest  : random splits; unusual tries get isolated quickly

Two-class model (learns from the owner AND from other people):
  - Random Forest     : many decision trees vote "owner" or "not owner"
    Note: this is an unfair advantage. In real life you don't have typing
    samples of the attacker. We train it on OTHER tries of the other people
    than the ones used for testing, but it has still seen those people.
"""
import os, sys
sys.path.insert(0, os.path.dirname(__file__))
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.svm import OneClassSVM
from evaluate import evaluate, equal_error_rate
from features import load_cmu


class OneClassSVMDetector:
    def fit(self, X):
        self.scaler = StandardScaler().fit(X)
        self.model = OneClassSVM(nu=0.1, gamma="scale").fit(self.scaler.transform(X))
        return self

    def score(self, X):
        return -self.model.decision_function(self.scaler.transform(X))


class IsolationForestDetector:
    def fit(self, X):
        self.model = IsolationForest(n_estimators=200, random_state=0).fit(X)
        return self

    def score(self, X):
        return -self.model.score_samples(X)


def evaluate_random_forest(X, subjects, n_train, n_impostor=5):
    """Same test as evaluate(), but the forest also gets impostor examples to learn from:
    tries number n_impostor+1 ... 2*n_impostor of every other person (never the test tries)."""
    X = np.asarray(X, dtype=float)
    subjects = np.asarray(subjects)
    people = np.unique(subjects)
    eers = {}
    for owner in people:
        own = X[subjects == owner]
        others = [X[subjects == s] for s in people if s != owner]
        train_imp = np.vstack([o[n_impostor:2 * n_impostor] for o in others])
        test_imp = np.vstack([o[:n_impostor] for o in others])
        X_train = np.vstack([own[:n_train], train_imp])
        y_train = np.r_[np.zeros(n_train), np.ones(len(train_imp))]
        rf = RandomForestClassifier(n_estimators=200, random_state=0).fit(X_train, y_train)
        eers[owner] = equal_error_rate(rf.predict_proba(own[n_train:])[:, 1],
                                       rf.predict_proba(test_imp)[:, 1])
    v = np.array(list(eers.values()))
    return v.mean(), v.std(), eers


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
        print(f"\n{name}: {subjects.nunique()} people")
        for model, cls in [("One-Class SVM (library)", OneClassSVMDetector),
                           ("Isolation Forest (library)", IsolationForestDetector)]:
            m, sd, _ = evaluate(cls, X, subjects, n_train=n_train)
            rows.append({"model": model, "data": name, "EER": round(m, 3), "EER_std": round(sd, 3)})
            print(f"  {model:28s} EER = {m:.3f}  (±{sd:.3f})")
        m, sd, _ = evaluate_random_forest(X, subjects, n_train=n_train)
        rows.append({"model": "Random Forest (library, sees impostors)", "data": name, "EER": round(m, 3), "EER_std": round(sd, 3)})
        print(f"  {'Random Forest (library)':28s} EER = {m:.3f}  (±{sd:.3f})")
    os.makedirs("results", exist_ok=True)
    pd.DataFrame(rows).to_csv("results/library_models.csv", index=False)
    print("\nSaved: results/library_models.csv")
