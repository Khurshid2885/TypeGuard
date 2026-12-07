# TypeGuard – Keystroke Biometrics Against Account Theft

**Team 43 · ApeX_2** · Artificial Intelligence, Inha University in Tashkent, Fall 2026

A stolen password gives an attacker full access to an account – for example on Telegram, where accounts
are often taken over by phishing the login code and the two-step verification password.
TypeGuard adds an invisible second check: it learns the unique rhythm with which each person types their
password (how long keys are held, the gaps between keys) and flags a login as suspicious when the rhythm
does not match the owner – even if the password is correct. It never blocks anyone by itself: a flagged
login only asks for one extra verification step.

## Team

| Member | ID | Part |
|---|---|---|
| Xolmirzayev Xurshid (lead) | U2310291 | Own neural network (NumPy autoencoder), model comparison, integration |
| Valijonov Bahodirjon | U2310274 | Data cleaning, feature extraction, own baseline models, CMU benchmark |
| Yusupov Azizbek | U2310301 | Data-collection page, evaluation (FAR/FRR/EER), library models |
| Valitov Azat | U2310275 | Demo application, charts, report and presentation |

## Run the demo

```
python3 -m pip install -r requirements.txt      # once
python3 -m uvicorn app.server:app
```
Windows: use `python` instead of `python3`. Then open **http://127.0.0.1:8000** in Chrome.
Register (type your password 15 times), then log in. Details: [`app/README.md`](app/README.md).

## Reproduce the results

```
python3 src/baseline.py             # own baseline models on the CMU benchmark
python3 src/prepare_own_data.py     # clean our collected data, extract features
python3 src/baseline_own_data.py    # own baseline models on our data
python3 src/library_models.py       # One-Class SVM, Isolation Forest, Random Forest
python3 src/neural_net.py           # own neural network (autoencoder, NumPy)
python3 src/experiments.py          # cleaning, settings, data-version and demo-limit comparisons
python3 src/make_charts.py          # charts in results/charts/
```

## Project structure

```
collect/            data-collection page (open index.html in a browser)
data/raw/           our collected typing data, one anonymised JSON file per participant
data/processed/     cleaned timing features (same format as the CMU dataset)
data/cmu/           CMU Keystroke Dynamics benchmark dataset
src/                cleaning, features, models, evaluation, charts
results/            result tables, cleaning report, charts
app/                demo application (FastAPI back end + web page)
docs/               data format
```

## Main results (Equal Error Rate, lower is better)

| Model | Built by | CMU (51 people) | Ours, Latin (15 people) | Ours, Cyrillic (12 people) |
|---|---|---|---|---|
| Euclidean distance | team | 17.1% | 30.6% | 17.6% |
| Manhattan distance | team | 15.3% | 20.7% | 12.1% |
| **Manhattan scaled (final model)** | **team** | **9.6%** | **11.0%** | **4.8%** |
| Autoencoder neural network | team (NumPy) | 10.5% | 14.3% | 7.8% |
| One-Class SVM | scikit-learn | 10.6% | 13.8% | 7.4% |
| Isolation Forest | scikit-learn | 8.5% | 19.7% | 11.4% |
| Random Forest* | scikit-learn | 3.0% | 3.0% | 4.9% |

\* Random Forest also learns from impostors' typing, which a real system never has.
Full numbers: `results/comparison.csv`. Our data: 16 participants, 1,462 raw password tries, 535 used after cleaning.

**Why Manhattan scaled is our final model:** it is the best *fair* model on our own data (Random Forest needs
impostors' typing, which a real system never has), it beats our neural network and the library one-class
models, it is fast, and every decision it makes can be explained.

## Experiments (same metric, same test data – `results/experiments.csv`)

| What we compared | Options | Result (EER, Latin / Cyrillic) | Chosen |
|---|---|---|---|
| Data preparation | basic / full cleaning / full cleaning + drop 5 warm-up tries | 16.0/13.8 · 17.3/12.1 · **11.0/4.8**% | warm-up removed ✔ |
| Neural network bottleneck | 4 / 8 / 16 numbers | **14.3/7.8** · 16.8/7.4 · 16.0/8.7% | 4 (best on average) ✔ |
| Data version | first 10 participants collected / all 16 | 9.2/6.7 · 11.0/4.8% | all 16 (more people = harder, more honest test) ✔ |
| Demo limit (Latin) | 1.2× / 1.5× / 2.0× typical score | owners flagged 36/8/3%, impostors let in 6/21/44% | 1.5× ✔ |

The warm-up finding matches what we saw in the data: people type the same password about 37% faster at
the end of a session than at the start, so their first tries do not show their real rhythm.

## Reused work and tools (disclosure)

- **CMU Keystroke Dynamics Benchmark Dataset** – Killourhy & Maxion (2009), Carnegie Mellon University. Used as a public benchmark.
- **Libraries:** NumPy, pandas, scikit-learn (One-Class SVM, Isolation Forest, Random Forest, ROC curve), matplotlib, FastAPI, Uvicorn.
- **AI assistant:** Claude (Anthropic) was used to help write code and documentation. Every team member is responsible for and can explain their own part.

Built by the team: the data-collection page, the collected dataset, the cleaning pipeline, the feature
extraction, the baseline models, the neural network (including backpropagation), the evaluation, and the demo app.
