"""
Charts for the slides and the report.                Owner: Azat
Run after all other scripts. Saves PNG files to results/charts/.
"""
import glob, json, os, sys
sys.path.insert(0, os.path.dirname(__file__))
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from baseline import ManhattanScaledDetector
from evaluate import evaluate

OUT = "results/charts"
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 12, "axes.edgecolor": GRID,
                     "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": INK,
                     "axes.spines.top": False, "axes.spines.right": False})


def save(fig, name):
    os.makedirs(OUT, exist_ok=True)
    fig.savefig(os.path.join(OUT, name), dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("Saved:", os.path.join(OUT, name))


# 1) Model comparison --------------------------------------------------------
def chart_comparison():
    t = pd.read_csv("results/comparison.csv", index_col=0)
    t = t.sort_values("own_latin", ascending=False)
    names = [n.replace(" (library, sees impostors)", " (library)*").replace(" (own, NumPy)", " (own)")
             for n in t.index]
    y = np.arange(len(t))
    h = 0.26
    fig, ax = plt.subplots(figsize=(11, 6.2))
    n_lat = pd.read_csv("data/processed/own_latin.csv").subject.nunique()
    n_cyr = pd.read_csv("data/processed/own_cyrillic.csv").subject.nunique()
    for i, (col, label, c) in enumerate([("CMU", "CMU benchmark (51 people)", BLUE),
                                         ("own_latin", f"Our data – Latin ({n_lat} people)", ORANGE),
                                         ("own_cyrillic", f"Our data – Cyrillic ({n_cyr} people)", AQUA)]):
        vals = t[col].values * 100
        ax.barh(y + (1 - i) * h, vals, height=h - 0.03, color=c, label=label)
        for yy, v in zip(y + (1 - i) * h, vals):
            ax.text(v + 0.4, yy, f"{v:.1f}%", va="center", fontsize=9, color=MUTED)
    ax.set_yticks(y)
    ax.set_yticklabels(names)
    best = list(t.index).index("Manhattan scaled (own)")
    ax.get_yticklabels()[best].set_fontweight("bold")
    ax.set_xlabel("Equal Error Rate (%) – lower is better")
    ax.xaxis.grid(True, color=GRID)
    ax.set_axisbelow(True)
    ax.set_xlim(0, max(t.max()) * 100 + 4)
    ax.legend(loc="upper right", frameon=False)
    ax.set_title("Our own Manhattan-scaled model is the best fair model on our data",
                 loc="left", fontsize=15, color=INK, pad=14)
    fig.text(0.01, -0.02, "* Random Forest also learns from impostors' typing – a real system never has that data.",
             fontsize=10, color=MUTED)
    save(fig, "1_model_comparison.png")


# 2) Latin vs Cyrillic per person ---------------------------------------------
def chart_layouts():
    res = {}
    for block, n_train in [("latin", 15), ("cyrillic", 10)]:
        d = pd.read_csv(f"data/processed/own_{block}.csv")
        _, _, per = evaluate(ManhattanScaledDetector, d.drop(columns=["subject", "rep"]), d["subject"], n_train=n_train)
        res[block] = per
    people = sorted(set(res["latin"]) & set(res["cyrillic"]))
    labels = [f"P{i+1:02d}" for i in range(len(people))]
    lat = np.array([res["latin"][p] for p in people]) * 100
    cyr = np.array([res["cyrillic"][p] for p in people]) * 100
    x = np.arange(len(people))
    fig, ax = plt.subplots(figsize=(11, 5.2))
    ax.bar(x - 0.2, lat, width=0.38, color=ORANGE, label=f"Latin  .tie5Roanl  (avg {lat.mean():.1f}%)")
    ax.bar(x + 0.2, cyr, width=0.38, color=AQUA, label=f"Cyrillic  лимон5Каша  (avg {cyr.mean():.1f}%)")
    for xx, v in list(zip(x - 0.2, lat)) + list(zip(x + 0.2, cyr)):
        if v < 0.5:                                   # a perfect score, not a missing bar
            ax.text(xx, 0.4, "0%", ha="center", va="bottom", fontsize=10, color=MUTED)
    ax.set_ylim(0, max(lat.max(), cyr.max()) * 1.35)
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("Equal Error Rate (%)")
    ax.yaxis.grid(True, color=GRID)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, loc="upper right", ncol=2)
    ax.set_title("Typing biometrics work in both layouts – but some people are far less steady in one",
                 loc="left", fontsize=14, color=INK, pad=14)
    fig.text(0.01, -0.03, "Model: Manhattan scaled (own). Participants who completed both phrases. "
             "Labels are anonymous and do not match file names.", fontsize=10, color=MUTED)
    save(fig, "2_latin_vs_cyrillic.png")


# 3) People speed up ----------------------------------------------------------
def chart_speedup():
    rows = []
    for path in sorted(glob.glob("data/raw/typeguard_*.json")):
        data = json.load(open(path, encoding="utf-8"))
        latin = next(b for b in data["blocks"] if b["id"] == "latin")
        n = 0
        for a in latin["attempts"]:
            if not a["valid"]:
                continue
            n += 1
            downs = [e["t"] for e in a["events"] if e["type"] == "down"]
            rows.append({"file": path, "try": n, "seconds": (max(downs) - min(downs)) / 1000})
    d = pd.DataFrame(rows)
    d = d[d.seconds < 10]
    m = d.groupby("try").seconds.median()
    q1 = d.groupby("try").seconds.quantile(0.25)
    q3 = d.groupby("try").seconds.quantile(0.75)
    fig, ax = plt.subplots(figsize=(11, 5))
    ax.fill_between(m.index, q1, q3, color=BLUE, alpha=0.15, linewidth=0, label="middle half of people")
    ax.plot(m.index, m.values, color=BLUE, linewidth=2.5, label="median person")
    first, last = m.iloc[:5].mean(), m.iloc[-5:].mean()
    ax.annotate(f"{first:.1f} s", (3, first), xytext=(3, first + 0.35), ha="center", color=INK, fontsize=12, fontweight="bold")
    ax.annotate(f"{last:.1f} s", (28, last), xytext=(28, last + 0.35), ha="center", color=INK, fontsize=12, fontweight="bold")
    ax.set_xlabel("Try number (Latin password, correct tries only)")
    ax.set_ylabel("Seconds to type the password")
    ax.set_ylim(bottom=0)
    ax.yaxis.grid(True, color=GRID)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, loc="upper right")
    drop = (1 - last / first) * 100
    ax.set_title(f"People get about {drop:.0f}% faster while typing the same password – the 'fingerprint' drifts",
                 loc="left", fontsize=14, color=INK, pad=14)
    fig.text(0.01, -0.03, "That is why the demo keeps updating the owner's profile after every accepted login.",
             fontsize=10, color=MUTED)
    save(fig, "3_people_speed_up.png")


# 4) Data cleaning ------------------------------------------------------------
def chart_cleaning():
    r = pd.read_csv("results/cleaning_report.csv")
    raw = r.raw_tries.sum()
    steps = [("Raw tries typed", raw),
             ("Typo / Backspace / wrong layout", -r.dropped_invalid.sum()),
             ("Missing key events", -r.dropped_incomplete.sum()),
             ("Long pause (distracted)", -r.dropped_outlier.sum()),
             ("Warm-up (first 5 tries per phrase)", -r.dropped_warmup.sum()),
             ("Person with too few clean tries", -r.kept[~r.used].sum()),
             ("Used for training and testing", r.kept[r.used].sum())]
    fig, ax = plt.subplots(figsize=(11, 4.6))
    left = 0
    for i, (label, v) in enumerate(steps):
        y = len(steps) - 1 - i
        if i == 0 or i == len(steps) - 1:
            ax.barh(y, v, color=BLUE, height=0.6)
            ax.text(v + 8, y, f"{v}", va="center", fontweight="bold", color=INK)
            left = v
        else:
            ax.barh(y, -v, left=left + v, color="#c9c9c9", height=0.6)
            ax.text(left + 8, y, f"−{-v}", va="center", color=MUTED)
            left = left + v
    ax.set_yticks(range(len(steps)))
    ax.set_yticklabels([s[0] for s in reversed(steps)])
    ax.set_xlabel("Number of password tries")
    ax.xaxis.grid(True, color=GRID)
    ax.set_axisbelow(True)
    ax.set_title(f"Cleaning: {raw} raw tries from {r.subject.nunique()} people → {steps[-1][1]} used",
                 loc="left", fontsize=15, color=INK, pad=14)
    save(fig, "4_data_cleaning.png")


# 5) What our data preparation choices changed ------------------------------
def chart_preparation():
    e = pd.read_csv("results/experiments.csv")
    a = e[e.experiment == "A data preparation"]
    names = list(dict.fromkeys(a.setting))
    short = ["Basic\n(typos removed)", "Full cleaning", "Full cleaning\n+ warm-up removed"]
    x = np.arange(len(names))
    fig, ax = plt.subplots(figsize=(10, 4.8))
    for i, (block, c, lab) in enumerate([("own_latin", ORANGE, "Latin"), ("own_cyrillic", AQUA, "Cyrillic")]):
        vals = [a[(a.data == block) & (a.setting == n)].EER.values[0] * 100 for n in names]
        ax.bar(x + (i - 0.5) * 0.38, vals, width=0.36, color=c, label=lab)
        for xx, v in zip(x + (i - 0.5) * 0.38, vals):
            ax.text(xx, v + 0.3, f"{v:.1f}%", ha="center", fontsize=10, color=MUTED)
    ax.set_xticks(x)
    ax.set_xticklabels(short)
    ax.set_ylabel("Equal Error Rate (%)")
    ax.yaxis.grid(True, color=GRID)
    ax.set_axisbelow(True)
    ax.legend(frameon=False)
    ax.set_title("Removing each person's warm-up tries cut the error by a third to a half",
                 loc="left", fontsize=14, color=INK, pad=14)
    fig.text(0.01, -0.03, "Model: Manhattan scaled (own). All three versions tested on the same people.",
             fontsize=10, color=MUTED)
    save(fig, "5_data_preparation.png")


if __name__ == "__main__":
    chart_comparison()
    chart_layouts()
    chart_speedup()
    chart_cleaning()
    chart_preparation()
