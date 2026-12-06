"""
Extra experiments for model selection (guidelines, Section 03).     Owner: Xurshid

Same metric (EER) and same test rules (src/evaluate.py) for every row, so the
comparison is fair. Writes results/experiments.csv.

  A. Data preparation : how much does our cleaning help?
  B. Settings         : neural network bottleneck size
  C. Data versions    : results with the first 10 participants vs all of them
  D. Demo limit       : strict vs relaxed limit -> owners blocked vs impostors let in
"""
import glob, json, os, re, sys
sys.path.insert(0, os.path.dirname(__file__))
import numpy as np
import pandas as pd
from baseline import ManhattanScaledDetector
from evaluate import evaluate
from neural_net import AutoencoderDetector, SIZES
import neural_net
from prepare_own_data import try_to_features, MAX_HOLD, MAX_PAUSE

N_TRAIN = {"latin": 15, "cyrillic": 10}
rows = []


def log(group, block, setting, eer, std, note=""):
    rows.append({"experiment": group, "data": f"own_{block}", "setting": setting,
                 "EER": round(eer, 3), "EER_std": round(std, 3), "note": note})
    print(f"{group:18s} {block:9s} {setting:40s} EER = {eer:.3f}")


def build(block, outliers=True, min_tries=True, warmup=0, files=None):
    """Rebuild the feature table for one phrase with chosen cleaning steps."""
    out = []
    for path in files or sorted(glob.glob("data/raw/typeguard_*.json")):
        subj = re.match(r"typeguard_([^_]+)_", os.path.basename(path)).group(1)
        b = next(x for x in json.load(open(path, encoding="utf-8"))["blocks"] if x["id"] == block)
        mine = []
        for a in b["attempts"]:
            if not a["valid"]:
                continue
            f = try_to_features(a["events"], len(b["target"]) + 1)
            if f is None:
                continue
            if outliers:
                h = [v for k, v in f.items() if k.startswith("H.")]
                g = [v for k, v in f.items() if k.startswith("DD.")]
                if max(h) > MAX_HOLD or max(g) > MAX_PAUSE:
                    continue
            mine.append(f)
        mine = mine[warmup:]
        if len(mine) < N_TRAIN[block] + 3:          # the test itself needs a few tries
            continue
        out += [{"subject": subj, **f} for f in mine]
    df = pd.DataFrame(out)
    return df.drop(columns=["subject"]), df["subject"]


def eer(detector, X, s, block):
    m, sd, _ = evaluate(detector, X, s, n_train=N_TRAIN[block])
    return m, sd


if __name__ == "__main__":
    for block in ["latin", "cyrillic"]:
        # A. Data preparation - every variant is tested on the SAME people,
        #    otherwise a variant that leaves people out gets an easier test.
        variants = [("basic (only typo/Backspace removed)", dict(outliers=False, min_tries=False)),
                    ("full cleaning (our pipeline)", dict()),
                    ("full cleaning + drop 5 warm-up tries", dict(warmup=5))]
        built = [(name, *build(block, **kw)) for name, kw in variants]
        common = set.intersection(*[set(s) for _, _, s in built])
        for name, X, s in built:
            keep = s.isin(common).values
            log("A data preparation", block, name,
                *eer(ManhattanScaledDetector, X[keep], s[keep], block),
                note=f"same {len(common)} people for all variants, {keep.sum()} tries")

        X, s = build(block, warmup=5)
        # B. Settings: neural network bottleneck
        for size in [4, 8, 16]:
            neural_net.SIZES = [None, 16, size, 16, None]
            log("B NN bottleneck", block, f"autoencoder 31-16-{size}-16-31", *eer(AutoencoderDetector, X, s, block))
        neural_net.SIZES = [None, 16, 4, 16, None]

        # B and C use the final pipeline (full cleaning + warm-up removed)
        X, s = build(block, warmup=5)

        # C. Data versions: first 10 participants (by collection time) vs all
        files = sorted(glob.glob("data/raw/typeguard_*.json"), key=lambda p: p.split("_")[-1])
        X10, s10 = build(block, warmup=5, files=files[:10])
        log("C data version", block, "first 10 participants", *eer(ManhattanScaledDetector, X10, s10, block),
            note=f"{s10.nunique()} people")
        log("C data version", block, "all participants", *eer(ManhattanScaledDetector, X, s, block),
            note=f"{s.nunique()} people")

    # D. Demo limit (Latin): limit = factor x owner's typical score
    X, s = build("latin", warmup=5)
    X, s = X.values, s.values
    for factor in [1.2, 1.5, 2.0]:
        frr, far = [], []
        for p in np.unique(s):
            own = X[s == p]
            tr, te = own[:15], own[15:]
            loo = [ManhattanScaledDetector().fit(np.delete(tr, i, 0)).score(tr[i:i + 1])[0] for i in range(len(tr))]
            limit = factor * np.median(loo)
            m = ManhattanScaledDetector().fit(tr)
            frr.append((m.score(te) > limit).mean())
            far.append((m.score(X[s != p]) <= limit).mean())
        rows.append({"experiment": "D demo limit", "data": "own_latin", "setting": f"limit = {factor} x typical",
                     "EER": None, "EER_std": None,
                     "note": f"owners flagged {np.mean(frr):.0%}, impostors let in {np.mean(far):.0%}"})
        print(f"D demo limit       latin     limit = {factor} x typical  -> owners flagged {np.mean(frr):.0%}, impostors let in {np.mean(far):.0%}")

    pd.DataFrame(rows).to_csv("results/experiments.csv", index=False)
    print("\nSaved: results/experiments.csv")
