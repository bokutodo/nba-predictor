#  NBA Playoffs Predictor

A machine-learning web app that predicts the winner of an NBA playoff matchup. It is trained on **15 seasons of playoff games (2010–2024)** using team-level advanced statistics from [Basketball-Reference](https://www.basketball-reference.com/).

**Live site: https://bokutodo.github.io/nba-predictor/**

Pick a home team, an away team and a season, and the site shows the following, updating as you change any input:

- the predicted winner and a win-probability split,
- the key matchup indicators (Net Rating, True Shooting and SRS edges),
- a side-by-side stat comparison,
- a **SHAP** chart of which stats drove the prediction,
- the two teams' playoff head-to-head history.

You can also **simulate injuries** by shifting either team's offensive or defensive rating, and share any matchup by copying the URL.

The site is static: the model runs in your browser, and a scheduled GitHub Actions pipeline refreshes the data, retrains the model and redeploys the site. The original Streamlit app (`app.py`) is still available for local use.

---

## Features

- **Stacking ensemble:** XGBoost and LightGBM, each tuned with Optuna, combined by a logistic-regression meta-learner.
- **Time-aware, leak-free validation:** `TimeSeriesSplit` cross-validation. Imputation and scaling are fitted inside each fold, so no statistic from future games leaks into training.
- **Explainable predictions:** per-feature SHAP values with plain-English labels.
- **Injury simulator:** sliders that shift each team's ORtg and DRtg before predicting.
- **Head-to-head history:** per-season playoff win rate between the two selected teams.
- **Stat glossary:** 12 stats explained in plain English, split into "what you'll hear on TV" and "model-specific".
- **Team branding:** official logos and colours for all 30 franchises in a dark UI.
- **Runs in the browser:** the trained model is exported to JSON and evaluated in JavaScript, SHAP included, so the site is static and hosted free on GitHub Pages.
- **Automated pipeline:** a GitHub Actions workflow re-scrapes the data daily, retrains weekly, tests everything and republishes the site.
- **Shareable matchups:** the URL holds the selected teams, season and injury adjustments.
- **One-click dev environment:** a Dev Container / Codespaces config that installs everything and starts the Streamlit version.

---

## How it works

```
Basketball-Reference ──▶ ingest.py ──▶ features.py ──▶ train.py ──▶ model.pkl
                          (scrape)    (19 raw          (Optuna +       │
                                       features)        stacking)      ▼
                                                         ┌─────────────┴─────────────┐
                                                         ▼                           ▼
                                                  export_web.py               predict.py (+SHAP)
                                                  (model → JSON)                     │
                                                         │                           ▼
                                                         ▼                    app.py (Streamlit,
                                                  web/ (static site,           optional, local)
                                                  GitHub Pages)
```

1. **Ingest** (`src/ingest.py`): scrapes each season's team advanced stats and every playoff game result.
2. **Features** (`src/features.py`): matches each game to both teams' season stats and builds 19 features: 7 matchup differences (SRS, ORtg vs DRtg, DRtg vs ORtg, Net Rating, TS%, TOV%, ORB%) plus 6 raw stats for each team.
3. **Train** (`src/train.py`): wraps each model in a pipeline (median imputer → scaler → model) and runs 40 Optuna trials each for XGBoost and LightGBM, optimising ROC-AUC. It stacks the two models, evaluates with 5-fold time-series CV (AUC, log-loss, F1) and refits on all the data.
4. **Predict** (`src/predict.py`): builds a feature vector for any two teams, returns P(home win) and explains the prediction with SHAP.
5. **Export** (`src/export_web.py`): turns the fitted pipeline into plain arrays (imputer medians, scaler means and scales, every XGBoost and LightGBM tree, the meta-learner weights) and writes `web/data/*.json`. Before writing, it re-evaluates the exported trees in Python and checks they reproduce `model.predict_proba` on every game.
6. **Serve** (`web/`): a static page. `web/js/model.js` runs the same maths in the browser, including exact TreeSHAP for the XGBoost model, so predictions and explanations match Python to about 1e-7. `app.py` is the older Streamlit version of the same UI, kept for local use.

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

Just open the **[live site](https://bokutodo.github.io/nba-predictor/)**. To run it locally:

```bash
git clone https://github.com/bokutodo/nba-predictor.git nbaPredictor
cd nbaPredictor

python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt

python src/export_web.py           # writes web/data/*.json from the committed model
python -m http.server -d web 8000  # then open http://localhost:8000
```

The trained model and processed data are committed, so no training is needed. `web/data/` is generated, not committed.

The Streamlit version still works too: `streamlit run app.py`, then open http://localhost:8501.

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
python src/export_web.py # check and export the model + data for the website
```

| Step | Writes |
|---|---|
| `ingest.py` | `data/raw/bref_advanced.parquet`, `data/raw/playoff_games.parquet` |
| `features.py` | `data/processed/features.parquet`, `data/processed/team_stats.parquet` |
| `train.py` | `data/models/model.pkl`, `xgb_params.pkl`, `lgbm_params.pkl`, `metrics.json` |
| `export_web.py` | `web/data/model.json`, `teams.json`, `h2h.json`, `meta.json` |

`ingest.py` options:
- `--incremental`: re-scrape only from the latest stored season onward and merge the results into the existing files.
- `--start YEAR` / `--end YEAR`: limit the season range. Season years are the year the season ends, so 2024 means 2023-24.

> Please be polite to Basketball-Reference. The scraper already waits 4 s between seasons, so don't remove that delay.

---

## Project structure

```
nbaPredictor/
├── web/                    # Static website (GitHub Pages)
│   ├── index.html
│   ├── css/style.css
│   ├── js/model.js         # In-browser model + TreeSHAP
│   ├── js/app.js           # UI
│   ├── js/branding.js      # Team logos and colours
│   ├── js/glossary.js      # Stat glossary text
│   └── data/               # Generated by export_web.py (not committed)
├── app.py                  # Streamlit front-end (optional, local)
├── src/
│   ├── ingest.py           # Basketball-Reference scraper
│   ├── features.py         # Cleaning and feature engineering (raw features)
│   ├── train.py            # Optuna tuning + stacking ensemble + evaluation
│   ├── predict.py          # Inference + SHAP explanations
│   ├── viz.py              # Matplotlib/Seaborn chart helpers
│   ├── teams.py            # Historical name → current franchise mapping
│   └── export_web.py       # Model + data → JSON for the website
├── data/
│   ├── raw/                # Scraped parquet files
│   ├── processed/          # Model-ready feature matrix
│   └── models/             # Trained model pipeline, best hyperparameters, CV metrics
├── tests/                  # pytest suite
├── .github/workflows/      # pipeline.yml (refresh, retrain, deploy), tests.yml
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

The suite has 64 tests and runs in about 10 seconds, with no network access. It covers:
- franchise-name mapping;
- every feature formula;
- that the inference vector matches the training features;
- that preprocessing is fitted only on each fold's training rows (no leakage);
- incremental ingest merging, with scraping stubbed out;
- head-to-head history;
- the website export: the exported JSON, and `web/js/model.js` run under Node.js, reproduce the scikit-learn pipeline's probabilities and `shap.TreeExplainer`'s values (these tests skip if `node` isn't installed);
- sanity checks on the committed model and on the generated site data.

See [breakdown.md §14](breakdown.md#14-tests) for details.

---

## Automation

Everything runs in one workflow, `pipeline.yml`:

```
ingest.py --incremental → features.py → [train.py] → export_web.py → pytest → commit data/ → deploy web/ to GitHub Pages
```

| Trigger | Fetch data + rebuild features | Retrain | Deploy site |
|---|---|---|---|
| Daily, 13:00 UTC | ✓ | | ✓ |
| Mondays, 14:00 UTC | ✓ | ✓ | ✓ |
| Push to `main` | | | ✓ (from the committed model and data) |
| Manual (**Actions → Pipeline → Run workflow**) | ✓ | if "Retrain" is ticked | ✓ |

Nothing is committed or published unless the export check and the whole test suite pass. If scraping fails (for example, rate limiting), the run carries on with the data already in the repo, so the site still deploys. `tests.yml` runs the suite on other branches and on pull requests.

It is a single workflow because commits pushed with the built-in `GITHUB_TOKEN` don't trigger other workflows.

**Setup (once):** set **Settings → Pages → Source** to **GitHub Actions**, and **Settings → Actions → General → Workflow permissions** to **Read and write**.

---

## Tech stack

**Python 3.11** · pandas · NumPy · scikit-learn · XGBoost · LightGBM · Optuna · SHAP · Matplotlib · Seaborn · Streamlit · vanilla JavaScript · GitHub Pages · PyArrow · requests · pytest · GitHub Actions

---

## Limitations & known issues

- **Team-season stats only.** The model sees each team's full-season ratings, not player availability, rest, seeding or form within a series. The injury sliders are a rough manual stand-in.
- **Predicts single games, not series.** The probability is for one game with the selected home team.
- **Modest signal.** Cross-validated ROC-AUC is about 0.66. Playoff games are noisy, so read the probabilities as tendencies, not certainties.
- **Current-season stats are partial.** When you pick the in-progress season, predictions use the stats so far.
- **The site is only as fresh as the last pipeline run.** Stats update daily and the model retrains weekly. Between retrains, newly scraped playoff games show up in the head-to-head chart, but the model hasn't learned from them yet.
- **Injury sliders have a small effect.** The tree models react to rating changes in steps and the strength-gap features dominate, so even a 10-point ORtg drop often moves the probability by only a point or two.
- **Logos load from the NBA's CDN.** If it's unreachable, the site hides the logos and still works.

See [breakdown.md §11–12](breakdown.md#11-known-issues--limitations) for details, recently fixed bugs and suggested improvements.

---

## Disclaimer

This project is for learning and entertainment only. NBA playoff games are highly variable: upsets, injuries and hot shooting nights are all outside what this model can see. **Do not use it for betting.**

Data comes from [Basketball-Reference](https://www.basketball-reference.com/) (Sports Reference LLC). Team names and logos belong to the NBA and its teams and are used here for identification only.

## License

Released under the [Apache License 2.0](LICENSE).
