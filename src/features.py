"""
Feature loading for TypeGuard.                         Owner: Bahodirjon

Three kinds of timing features (all in seconds):
  H  = hold time        : how long one key is pressed (key up - key down)
  DD = down-down time   : from pressing one key to pressing the next
  UD = up-down time     : from releasing one key to pressing the next (can be negative)
"""
import pandas as pd

CMU_PATH = "data/cmu/DSL-StrongPasswordData.csv"


def load_cmu(path=CMU_PATH):
    """Load the CMU dataset.

    Returns
      X        : table of timing features, one row per typed password (31 columns)
      subjects : who typed each row (e.g. 's002')
    """
    df = pd.read_csv(path)
    feature_cols = [c for c in df.columns if c.startswith(("H.", "DD.", "UD."))]
    X = df[feature_cols].astype(float)
    subjects = df["subject"]
    return X, subjects


if __name__ == "__main__":
    X, subjects = load_cmu()
    print("Rows (typed passwords):", len(X))
    print("People:", subjects.nunique())
    print("Features per row:", X.shape[1])
    print("Feature names:", list(X.columns[:6]), "...")
