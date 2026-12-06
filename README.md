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

| Model | Built by | CMU (51 people) | Ours, Latin | Ours, Cyrillic |
|---|---|---|---|---|
| Euclidean distance | team | 17.1% | 25.4% | 24.7% |
| Manhattan distance | team | 15.3% | 19.3% | 18.0% |
| **Manhattan scaled (final model)** | **team** | **9.6%** | **11.5%** | **11.6%** |
| Autoencoder neural network | team (NumPy) | 10.2% | 15.9% | 16.2% |
| One-Class SVM | scikit-learn | 10.6% | 16.5% | 13.5% |
| Isolation Forest | scikit-learn | 8.5% | 13.0% | 12.9% |
| Random Forest* | scikit-learn | 3.0% | 3.9% | 13.9% |

\* Random Forest also learns from impostors' typing, which a real system never has.
Full numbers: `results/comparison.csv`. Results on our data will be updated with the final participant set.

## Reused work and tools (disclosure)

- **CMU Keystroke Dynamics Benchmark Dataset** – Killourhy & Maxion (2009), Carnegie Mellon University. Used as a public benchmark.
- **Libraries:** NumPy, pandas, scikit-learn (One-Class SVM, Isolation Forest, Random Forest, ROC curve), matplotlib, FastAPI, Uvicorn.
- **AI assistant:** Claude (Anthropic) was used to help write code and documentation. Every team member is responsible for and can explain their own part.

Built by the team: the data-collection page, the collected dataset, the cleaning pipeline, the feature
extraction, the baseline models, the neural network (including backpropagation), the evaluation, and the demo app.
