#  NBA Playoffs Predictor

A machine-learning web app that predicts the winner of an NBA playoff matchup. It is trained on **15 seasons of playoff games (2010–2024)** using team-level advanced statistics from [Basketball-Reference](https://www.basketball-reference.com/).

Pick a home team, an away team and a season, and the app shows:

- the predicted winner and a win-probability split,
- the key matchup indicators (Net Rating, True Shooting and SRS edges),
- a side-by-side stat comparison,
- a **SHAP** chart of which stats drove the prediction,
- the two teams' playoff head-to-head history.

You can also **simulate injuries** by shifting either team's offensive or defensive rating.

---

## Features

- **Stacking ensemble:** XGBoost and LightGBM, each tuned with Optuna, combined by a logistic-regression meta-learner.
- **Time-aware, leak-free validation:** `TimeSeriesSplit` cross-validation. Imputation and scaling are fitted inside each fold, so no statistic from future games leaks into training.
- **Explainable predictions:** per-feature SHAP values with plain-English labels.
- **Injury simulator:** sliders that shift each team's ORtg and DRtg before predicting.
- **Head-to-head history:** per-season playoff win rate between the two selected teams.
- **Stat glossary:** 12 stats explained in plain English, split into "what you'll hear on TV" and "model-specific".
- **Team branding:** official logos and colours for all 30 franchises in a dark UI.
- **Automated refresh:** GitHub Actions re-scrape the data daily and retrain the model weekly.
- **One-click dev environment:** a Dev Container / Codespaces config that installs everything and starts the app.

---

## How it works

```
Basketball-Reference ──▶ ingest.py ──▶ features.py ──▶ train.py ──▶ model.pkl
                          (scrape)    (19 raw          (Optuna +       │
                                       features)        stacking)      ▼
                                                              predict.py (+SHAP)
                                                                       │
                                                                       ▼
                                                                 app.py (Streamlit)
```

1. **Ingest** (`src/ingest.py`): scrapes each season's team advanced stats and every playoff game result.
2. **Features** (`src/features.py`): matches each game to both teams' season stats and builds 19 features: 7 matchup differences (SRS, ORtg vs DRtg, DRtg vs ORtg, Net Rating, TS%, TOV%, ORB%) plus 6 raw stats for each team.
3. **Train** (`src/train.py`): wraps each model in a pipeline (median imputer → scaler → model) and runs 40 Optuna trials each for XGBoost and LightGBM, optimising ROC-AUC. It stacks the two models, evaluates with 5-fold time-series CV (AUC, log-loss, F1) and refits on all the data.
4. **Predict** (`src/predict.py`): builds a feature vector for any two teams, returns P(home win) and explains the prediction with SHAP.
5. **Serve** (`app.py`): the Streamlit UI.

**Dataset:** 1,252 playoff games and 450 team-seasons. The home team wins **60.9%** of these games, which is the baseline the model has to beat.

Historical team names (e.g. *Charlotte Bobcats*, *New Orleans Hornets*) are mapped to current franchises in `src/teams.py`, so a team's history carries across renames.

### Model performance

Results from 5-fold time-series cross-validation, with preprocessing fitted inside each fold:

| Metric | Score |
|---|---|
| ROC-AUC | **0.658 ± 0.040** |
| Log-loss | 0.651 (always predicting the 60.9% home-win rate scores ≈ 0.669) |
| F1 | 0.745 |

For a file-by-file walkthrough, see **[breakdown.md](breakdown.md)**.

---

## Quick start

The trained model and processed data are committed, so you can run the app straight away.

```bash
git clone <repo-url> nbaPredictor
cd nbaPredictor

python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt

streamlit run app.py
```

Open http://localhost:8501.

> **Linux note:** LightGBM needs OpenMP. On Debian/Ubuntu run `sudo apt install libgomp1` (listed in `packages.txt`). On macOS, `brew install libomp` may be needed.

### Using GitHub Codespaces / Dev Containers
Open the repo in a Codespace, or choose **Reopen in Container** in VS Code. The container installs every dependency and starts Streamlit on port 8501 automatically.

---

## Rebuilding the pipeline

Run these from the repo root:

```bash
python src/ingest.py     # scrape 2010 → current season (~3 min, rate-limited)
python src/features.py   # build features.parquet + team_stats.parquet (raw values)
python src/train.py      # tune, evaluate (prints per-fold AUC / log-loss / F1), save model
```

| Step | Writes |
|---|---|
| `ingest.py` | `data/raw/bref_advanced.parquet`, `data/raw/playoff_games.parquet` |
| `features.py` | `data/processed/features.parquet`, `data/processed/team_stats.parquet` |
| `train.py` | `data/models/model.pkl`, `xgb_params.pkl`, `lgbm_params.pkl` |

`ingest.py` options:
- `--incremental`: re-scrape only from the latest stored season onward and merge the results into the existing files.
- `--start YEAR` / `--end YEAR`: limit the season range. Season years are the year the season ends, so 2024 means 2023-24.

> Please be polite to Basketball-Reference. The scraper already waits 4 s between seasons, so don't remove that delay.

---

## Project structure

```
nbaPredictor/
├── app.py                  # Streamlit front-end
├── src/
│   ├── ingest.py           # Basketball-Reference scraper
│   ├── features.py         # Cleaning and feature engineering (raw features)
│   ├── train.py            # Optuna tuning + stacking ensemble + evaluation
│   ├── predict.py          # Inference + SHAP explanations
│   ├── viz.py              # Matplotlib/Seaborn chart helpers
│   └── teams.py            # Historical name → current franchise mapping
├── data/
│   ├── raw/                # Scraped parquet files
│   ├── processed/          # Model-ready feature matrix
│   └── models/             # Trained model pipeline, best hyperparameters
├── tests/                  # pytest suite
├── .github/workflows/      # Daily ingest, weekly retrain, tests
├── .devcontainer/          # Codespaces / VS Code container config
├── requirements.txt
├── packages.txt            # apt packages (libgomp1)
├── breakdown.md            # Detailed technical breakdown
└── LICENSE                 # Apache 2.0
```

---

## Tests

```bash
python -m pytest
```

The suite has 56 tests and runs in about 5 seconds, with no network access. It covers:
- franchise-name mapping;
- every feature formula;
- that the inference vector matches the training features;
- that preprocessing is fitted only on each fold's training rows (no leakage);
- incremental ingest merging, with scraping stubbed out;
- head-to-head history;
- sanity checks on the committed model.

See [breakdown.md §14](breakdown.md#14-tests) for details.

---

## Automation

| Workflow | Schedule | What it does |
|---|---|---|
| `daily_ingest.yml` | Daily, 13:00 UTC | Runs `ingest.py --incremental` and commits any changes to `data/raw/` |
| `weekly_retrain.yml` | Mondays, 14:00 UTC | Runs `features.py` and `train.py`, runs the tests, then commits the new model artifacts only if they pass |
| `tests.yml` | Every push and PR | Runs the pytest suite |

Both workflows can also be started by hand from the **Actions** tab. To let them push commits, enable **Settings → Actions → General → Workflow permissions → Read and write**.

---

## Tech stack

**Python 3.11** · pandas · NumPy · scikit-learn · XGBoost · LightGBM · Optuna · SHAP · Matplotlib · Seaborn · Streamlit · PyArrow · requests · pytest · GitHub Actions

---

## Limitations & known issues

- **Team-season stats only.** The model sees each team's full-season ratings, not player availability, rest, seeding or form within a series. The injury sliders are a rough manual stand-in.
- **Predicts single games, not series.** The probability is for one game with the selected home team.
- **Modest signal.** Cross-validated ROC-AUC is about 0.66. Playoff games are noisy, so read the probabilities as tendencies, not certainties.
- **Current-season stats are partial.** When you pick the in-progress season, predictions use the stats so far.

See [breakdown.md §11–12](breakdown.md#11-known-issues--limitations) for details, recently fixed bugs and suggested improvements.

---

## Disclaimer

This project is for learning and entertainment only. NBA playoff games are highly variable: upsets, injuries and hot shooting nights are all outside what this model can see. **Do not use it for betting.**

Data comes from [Basketball-Reference](https://www.basketball-reference.com/) (Sports Reference LLC). Team names and logos belong to the NBA and its teams and are used here for identification only.

## License

Released under the [Apache License 2.0](LICENSE).
