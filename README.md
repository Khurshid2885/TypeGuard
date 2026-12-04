# TypeGuard – Keystroke Biometrics Against Account Theft

**Team 43 · ApeX_2** · Artificial Intelligence, Inha University in Tashkent, Fall 2026

A stolen password gives an attacker full access to an account. TypeGuard adds an invisible
second check: it learns the unique rhythm with which each person types their password
(how long keys are held, the gaps between keys) and flags a login as suspicious when the
rhythm does not match the owner – even if the password is correct.

## Team

| Member | ID | Part |
|---|---|---|
| Xolmirzayev Xurshid (lead) | U2310291 | Own neural network, model comparison, integration |
| Valijonov Bahodirjon | U2310274 | Data cleaning, feature extraction, own baseline, CMU benchmark |
| Yusupov Azizbek | U2310301 | Data-collection page, collecting data, library models, evaluation |
| Valitov Azat | U2310275 | Demo application, README, report and presentation |

## Project structure

```
collect/        data-collection page (open index.html in a browser)
data/raw/       our collected typing files (one JSON per participant)
data/cmu/       CMU Keystroke Dynamics dataset (DSL-StrongPasswordData.csv)
docs/           data format and notes
```

More folders (models, experiments, demo app) are added as the project grows.

## Collecting data

1. Open `collect/index.html` in Chrome, Safari or Edge (double-click it – no install needed).
2. Give each participant an ID (P01, P02, …) and write down who is who on paper only.
3. The participant types `.tie5Roanl` 30 times (English layout) and `лимон5Каша` 20 times (Russian layout).
4. A file `typeguard_<ID>_<time>.json` downloads automatically. Move it into `data/raw/`.

See `docs/data_format.md` for what is inside each file.

## Reused work and tools (disclosure)

- **CMU Keystroke Dynamics Benchmark Dataset** – Killourhy & Maxion (2009), Carnegie Mellon University. Used as a public benchmark.
- **Libraries:** NumPy, pandas, scikit-learn, PyTorch, matplotlib, FastAPI.
- **AI assistant:** Claude (Anthropic) was used to help write code and documentation. Every team member is responsible for and can explain their own part.
