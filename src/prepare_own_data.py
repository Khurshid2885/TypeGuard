"""
Cleaning + feature extraction for OUR collected data.        Owner: Bahodirjon

Input : data/raw/typeguard_<ID>_<time>.json  (one file per participant)
Output: data/processed/own_latin.csv, data/processed/own_cyrillic.csv
        results/cleaning_report.csv, results/cleaning_example.txt

Cleaning steps (each one is counted in the report):
  1. drop tries marked invalid by the page (typo, used Backspace, wrong layout)
  2. drop tries whose key events are incomplete (a key press without a release)
  3. drop outlier tries with a very long pause (participant got distracted)
  4. drop each person's first 5 clean tries per phrase as WARM-UP: people are
     still getting used to the phrase (they get faster). Chosen by experiment,
     see src/experiments.py: on the same people this cut the error from about
     17% to 11% (Latin) and from 12% to 5% (Cyrillic).
  5. leave a person out of a phrase if too few clean tries are left
     (we need enough tries both to learn their rhythm and to test it)

Features (same style as the CMU dataset, all in seconds):
  H.<key>        hold time of each key
  DD.<a>.<b>     key-down of a  -> key-down of b
  UD.<a>.<b>     key-up of a    -> key-down of b
The Shift key itself is ignored, like in CMU ("R" typed with Shift counts as one key).
"""
import glob, json, os, re
import pandas as pd

RAW_DIR = "data/raw"
OUT_DIR = "data/processed"
MODIFIERS = {"Shift", "CapsLock", "Control", "Alt", "Meta"}
MAX_HOLD = 1.0      # seconds: a key held longer than this is not normal typing
MAX_PAUSE = 3.0     # seconds: a longer gap between two keys = distracted
WARMUP = 5                                  # first clean tries per phrase that are dropped
MIN_CLEAN = {"latin": 18, "cyrillic": 13}   # after warm-up: 15+3 and 10+3 (enough to learn and to test)


def subject_id(path):
    """Take the ID from the file NAME (the team fixes duplicate IDs by renaming files)."""
    return re.match(r"typeguard_([^_]+)_", os.path.basename(path)).group(1).upper()


def key_name(code):
    """Readable key names: KeyT -> t, Digit5 -> five, Period -> period, Enter -> Return."""
    special = {"Period": "period", "Enter": "Return", "NumpadEnter": "Return", "Digit5": "five"}
    if code in special:
        return special[code]
    if code.startswith("Key"):
        return code[3:].lower()          # physical key, same for Latin and Cyrillic layouts
    return code


def try_to_features(events, n_keys):
    """Turn raw key events of one try into a feature dict, or None if events are incomplete."""
    downs = [e for e in events if e["type"] == "down" and e["key"] not in MODIFIERS]
    if len(downs) != n_keys:
        return None
    keys, seen = [], {}
    for d in downs:
        up = next((e for e in events if e["type"] == "up" and e["code"] == d["code"] and e["t"] >= d["t"]), None)
        if up is None:
            return None
        name = key_name(d["code"])
        if len(d["key"]) == 1 and d["key"].isalpha() and d["key"].isupper():
            name = "Shift." + name               # same naming as CMU: H.Shift.r
        seen[name] = seen.get(name, 0) + 1
        if seen[name] > 1:                       # a key typed twice (e.g. "a" in "Каша")
            name = f"{name}{seen[name]}"
        keys.append((name, d["t"] / 1000, up["t"] / 1000))
    feats = {}
    for i, (name, down, up) in enumerate(keys):
        feats[f"H.{name}"] = up - down
        if i + 1 < len(keys):
            nxt_name, nxt_down, _ = keys[i + 1]
            feats[f"DD.{name}.{nxt_name}"] = nxt_down - down
            feats[f"UD.{name}.{nxt_name}"] = nxt_down - up
    return feats


def process():
    os.makedirs(OUT_DIR, exist_ok=True)
    os.makedirs("results", exist_ok=True)
    rows = {"latin": [], "cyrillic": []}
    report = []
    example_written = False

    for path in sorted(glob.glob(os.path.join(RAW_DIR, "typeguard_*.json"))):
        subj = subject_id(path)
        data = json.load(open(path, encoding="utf-8"))
        for block in data["blocks"]:
            n_keys = len(block["target"]) + 1          # characters + Enter
            counts = {"subject": subj, "block": block["id"], "raw_tries": len(block["attempts"]),
                      "dropped_invalid": 0, "dropped_incomplete": 0, "dropped_outlier": 0,
                      "dropped_warmup": 0}
            clean_seen = 0
            rep = 0
            for att in block["attempts"]:
                if not att["valid"]:
                    counts["dropped_invalid"] += 1
                    continue
                feats = try_to_features(att["events"], n_keys)
                if feats is None:
                    counts["dropped_incomplete"] += 1
                    continue
                holds = [v for k, v in feats.items() if k.startswith("H.")]
                gaps = [v for k, v in feats.items() if k.startswith("DD.")]
                if max(holds) > MAX_HOLD or max(gaps) > MAX_PAUSE:
                    counts["dropped_outlier"] += 1
                    continue
                clean_seen += 1
                if clean_seen <= WARMUP:
                    counts["dropped_warmup"] += 1
                    continue
                rep += 1
                rows[block["id"]].append({"subject": subj, "rep": rep, **feats})

                if not example_written and block["id"] == "latin":
                    with open("results/cleaning_example.txt", "w", encoding="utf-8") as f:
                        f.write(f"BEFORE (raw events of one try by {subj}, time in ms):\n")
                        for e in att["events"]:
                            f.write(f"  {e['type']:4s} {e['key']!r:10s} t={e['t']:.1f}\n")
                        f.write("\nAFTER (features in seconds):\n")
                        for k, v in feats.items():
                            f.write(f"  {k:22s} {v:.4f}\n")
                    example_written = True
            counts["kept"] = rep
            counts["used"] = rep >= MIN_CLEAN[block["id"]]
            if not counts["used"]:          # too few clean tries: leave this person out
                rows[block["id"]] = [r for r in rows[block["id"]] if r["subject"] != subj]
            report.append(counts)

    for block, block_rows in rows.items():
        pd.DataFrame(block_rows).to_csv(os.path.join(OUT_DIR, f"own_{block}.csv"), index=False)
    rep_df = pd.DataFrame(report)
    rep_df.to_csv("results/cleaning_report.csv", index=False)
    return rep_df


if __name__ == "__main__":
    rep = process()
    print(rep.to_string(index=False))
    print("\nTotal raw tries:", rep.raw_tries.sum(), "| clean:", rep.kept.sum(),
          "| used:", rep.kept[rep.used].sum())
    left_out = rep[~rep.used]
    for _, r in left_out.iterrows():
        print(f"Left out: {r.subject} ({r.block}) - only {r.kept} clean tries")
    print("Saved: data/processed/own_latin.csv, data/processed/own_cyrillic.csv")
    print("Saved: results/cleaning_report.csv, results/cleaning_example.txt")
