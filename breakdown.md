# NBA Playoffs Predictor — Full App Breakdown

> A machine-learning web app that predicts the winner of an NBA playoff game from team-level advanced statistics. It is trained on 15 playoff seasons (2009-10 through 2023-24; 1,252 games), uses an XGBoost + LightGBM stacking ensemble, and is served through a dark-themed Streamlit front-end with SHAP explanations.

---

## Table of Contents

1. [High-Level Architecture](#1-high-level-architecture)
2. [Project Structure](#2-project-structure)
3. [Data Pipeline](#3-data-pipeline)
   - 3.1 [Ingestion (`src/ingest.py`)](#31-ingestion)
   - 3.2 [Feature Engineering (`src/features.py`)](#32-feature-engineering)
4. [Model Training (`src/train.py`)](#4-model-training)
5. [Prediction & Explainability (`src/predict.py`)](#5-prediction--explainability)
6. [Visualisation Helpers (`src/viz.py`)](#6-visualisation-helpers)
7. [Streamlit Front-End (`app.py`)](#7-streamlit-front-end)
8. [Automation — GitHub Actions & Dev Container](#8-automation--github-actions--dev-container)
9. [Tech Stack Summary](#9-tech-stack-summary)
10. [Data Files & Artifacts](#10-data-files--artifacts)
11. [Known Issues & Limitations](#11-known-issues--limitations)
12. [Suggested Improvements](#12-suggested-improvements)
13. [How to Run](#13-how-to-run)
14. [Tests](#14-tests)

---

## 1. High-Level Architecture

```
Basketball-Reference (HTML)
        │
        ▼
  ┌────────────┐     ┌────────────────┐     ┌────────────┐     ┌──────────────┐
  │ ingest.py  │────▶│  features.py   │────▶│  train.py  │────▶│  model.pkl   │
  │  (scrape)  │     │ (clean + eng)  │     │ (Optuna +  │     │ (impute →    │
  └─────┬──────┘     │                │     │   stack)   │     │ scale→stack) │
        │            └───────┬────────┘     └────────────┘            │
  data/raw/            data/processed/                                ▼
  ├ bref_advanced       ├ features.parquet ─(H2H)────────┐     ┌────────────┐
  └ playoff_games       └ team_stats.parquet ────────────┼────▶│ predict.py │
                          (unscaled)                     └────▶│ (inference │
                                                               │  + SHAP)   │
                                                               └─────┬──────┘
                                                                     ▼
                                                               ┌────────────┐
                                                               │   app.py   │◀── viz.py
                                                               │ (Streamlit)│
                                                               └────────────┘
```

The pipeline runs in a fixed order: **scrape → clean → engineer features → train → serve.** Each stage is a standalone script that reads the previous stage's output from `data/`. Nothing is passed in memory between stages.

At runtime the app reads two processed files:
- `team_stats.parquet`: **unscaled** team-season stats. It drives the team and season pickers and is the input to each prediction.
- `features.parquet`: used only for the head-to-head chart.

`model.pkl` is a scikit-learn `Pipeline` (median imputer → `StandardScaler` → stacking ensemble), so it does all of its own preprocessing. `predict.py` passes it raw feature values. Every preprocessing statistic is fitted inside training, never on the full dataset up front, so cross-validation scores contain no look-ahead leakage.

`src/teams.py` maps every historical Basketball-Reference name (e.g. *Charlotte Bobcats*, *New Orleans Hornets*, *Los Angeles Clippers*) to its **current franchise name**. Team matching, logos and head-to-head history all use that franchise name.

---

## 2. Project Structure

```
nbaPredictor/
├── app.py                      # Streamlit web application (~870 lines)
├── src/
│   ├── ingest.py               # Scrapes Basketball-Reference; full or --incremental (~260 lines)
│   ├── features.py             # Cleans data, engineers 19 raw features, saves team stats (~280 lines)
│   ├── train.py                # Optuna tuning + stacking ensemble + CV evaluation (~165 lines)
│   ├── predict.py              # Team-stat lookup, inference, SHAP (~120 lines)
│   ├── viz.py                  # Matplotlib/Seaborn chart helpers (~150 lines)
│   └── teams.py                # Historical name → current franchise mapping
├── data/
│   ├── raw/
│   │   ├── bref_advanced.parquet    # 450 team-season rows × 32 cols
│   │   └── playoff_games.parquet    # 1,252 playoff games
│   ├── processed/
│   │   ├── features.parquet         # 1,252 rows × 24 cols (5 meta + 19 raw features)
│   │   └── team_stats.parquet       # 450 team-seasons, UNSCALED (used by the app)
│   └── models/
│       ├── model.pkl                # Fitted Pipeline: imputer → scaler → StackingClassifier
│       ├── xgb_params.pkl           # Best XGBoost params from Optuna
│       └── lgbm_params.pkl          # Best LightGBM params from Optuna
├── .github/workflows/
│   ├── daily_ingest.yml             # Cron: daily scrape at 13:00 UTC
│   ├── weekly_retrain.yml           # Cron: Monday retrain at 14:00 UTC (gated on tests)
│   └── tests.yml                    # pytest on every push / PR
├── .devcontainer/
│   └── devcontainer.json            # Codespaces / VS Code dev container
├── tests/                           # pytest suite (see §14)
├── pytest.ini                       # pytest config (adds src/ to the import path)
├── requirements.txt                 # Pinned Python dependencies (incl. pytest)
├── packages.txt                     # apt packages (libgomp1, needed by LightGBM)
├── LICENSE                          # Apache License 2.0
├── README.md
└── breakdown.md                     # This document
```

> `src/__pycache__/` and `.DS_Store` are currently tracked in git even though `.gitignore` excludes `__pycache__/`. See [§11](#11-known-issues--limitations).

---

## 3. Data Pipeline

### 3.1 Ingestion

**File:** `src/ingest.py` · **Entry point:** `fetch_all(start=2010, end=None, incremental=False)`

The script scrapes two datasets from Basketball-Reference for each season year. A season year is the year the season ends, so `2024` means the 2023-24 season.

#### Command-line options
| Flag | Default | Meaning |
|---|---|---|
| `--start` | `2010` | First season year |
| `--end` | current season | Last season year. `current_season()` rolls over in October, so Dec 2026 → `2027`. |
| `--incremental` | off | Re-scrape from the **latest season already stored** through `--end`, then merge into the existing parquet files |

```bash
python src/ingest.py                 # full scrape 2010 → current season (overwrites files)
python src/ingest.py --incremental   # refresh latest stored season + backfill newer ones
python src/ingest.py --start 2015 --end 2020
```

**Incremental merge rules (`_save` / `_merge`):**
- Only seasons that actually returned data replace existing rows. If a request fails, the data already stored for that season is kept.
- Before a season's playoffs start, its playoff page returns 404. That is caught and logged as expected, but the season's regular-season team stats are still saved, so the app can predict current-season matchups.

#### Helpers
- `get_html(url)`: a `requests.get` call with a desktop Chrome User-Agent and a 15 s timeout. It raises on HTTP errors.
- `extract_table(html, table_id)`: strips `<!--` and `-->` because bref hides many tables inside HTML comments, then calls `pd.read_html(..., attrs={"id": table_id})`.

#### A. Team Advanced Stats: `scrape_advanced_stats(year)`
- **URL:** `https://www.basketball-reference.com/leagues/NBA_{year}.html`
- **Tables tried in order:** `advanced-team` → `team-ratings` → `misc_stats`. The first non-empty one is used.
- **Cleanup:**
  - Multi-level headers are flattened to `Parent_Child`, e.g. `Offense Four Factors_TOV%`.
  - Repeated mid-table header rows and the `Team` / `Rk` / blank rows are dropped.
  - A `SEASON_YEAR` column is added.
- **Result:** 450 rows (30 teams × 15 seasons), 32 columns.

#### B. Playoff Game Results: `scrape_playoff_games(year)`
- **URL:** `https://www.basketball-reference.com/playoffs/NBA_{year}_games.html`
- Parses every table on the page. A table is kept only if it has a visitor/neutral column and a home column.
- **Column normalisation:**
  - Visitor → `AWAY_TEAM`, Home → `HOME_TEAM`, Date → `DATE`.
  - The two identically named `PTS` columns are resolved by position: the first is `AWAY_PTS`, the second is `HOME_PTS`.
  - Fallback: if the `PTS` columns can't be found, the first two mostly-numeric columns are used.
- Rows without both scores are dropped (unplayed games), as are repeated `Date` header rows.
- **Result:** 1,252 games. Columns: `DATE, AWAY_TEAM, AWAY_PTS, HOME_TEAM, HOME_PTS, SEASON_YEAR`.

#### Rate limiting & error handling
- `time.sleep(4)` between seasons, which keeps the request rate under bref's limit. A full scrape takes about 2–3 minutes.
- Errors for each season are caught and printed, and the loop continues. If nothing comes back for a dataset, its existing file is left untouched.

#### Output
| File | Rows | Description |
|---|---|---|
| `data/raw/bref_advanced.parquet` | 450 | Team-season advanced stats |
| `data/raw/playoff_games.parquet` | 1,252 | Individual playoff game results |

---

### 3.2 Feature Engineering

**File:** `src/features.py`

The script turns the raw data into a model-ready feature matrix in five steps. It deliberately fits **nothing**: imputation and scaling belong to the model pipeline in `train.py`.

#### Step 1: `build_team_lookup(bref)`
- Uses a `find_col` helper that matches a column by suffix, so it copes with mangled names like `Unnamed: 10_level_0_ORtg`.
- Maps the matched columns to `TEAM_NAME, SRS, ORTG, DRTG, PACE, TS_PCT, TOV_PCT, OREB_PCT`. TOV% and ORB% come from the **Offense Four Factors** group.
- Converts the stats to numbers and drops the `League Average` row, header rows and purely numeric rank rows.
- Strips bref's playoff marker `*` from team names (`"Boston Celtics*"` → `"Boston Celtics"`) and adds a `FRANCHISE` column with `teams.franchise()`.
- `save_team_stats()` writes this lookup, **unscaled**, to `data/processed/team_stats.parquet`.
- Prints the column mapping so you can check it when bref changes its layout.

#### Step 2: `clean_games(games)`
- Renames the old bref headers (`Visitor/Neutral`, `Home/Neutral`, `Date`) if they're still present.
- Re-derives `AWAY_PTS` and `HOME_PTS` from column positions 2 and 4. These match the layout `ingest.py` writes.
- Drops header rows and parses `DATE` to a datetime.

#### Step 3: `build_feature_rows(games, lookup)`
- For each game, `match_team_name()` looks up both teams' stats by an **exact franchise + season** match. There's no fuzzy matching, so "Hornets" can't collide across franchises. Misses are printed, become NaN and are later filled with the median. The current data has no misses.
- The label is `HOME_WIN = int(HOME_PTS > AWAY_PTS)`.

#### Step 4: `engineer_features(df)`
- Adds the net-rating and remaining difference features, then sorts the rows chronologically by `GAME_DATE`.

**The 19 model features:**

| Group | Features | Count |
|---|---|---|
| **Difference / matchup** | `SRS_DIFF`, `ORTG_DIFF`, `DRTG_DIFF`, `NET_RTG_DIFF`, `TS_DIFF`, `TOV_DIFF`, `OREB_DIFF` | 7 |
| **Home team raw** | `HOME_SRS`, `HOME_ORTG`, `HOME_DRTG`, `HOME_TS`, `HOME_TOV`, `HOME_OREB` | 6 |
| **Away team raw** | `AWAY_SRS`, `AWAY_ORTG`, `AWAY_DRTG`, `AWAY_TS`, `AWAY_TOV`, `AWAY_OREB` | 6 |

**How the difference features are defined:**

| Feature | Formula | Meaning (positive = …) |
|---|---|---|
| `SRS_DIFF` | Home SRS − Away SRS | home is stronger overall |
| `ORTG_DIFF` | Home ORtg − **Away DRtg** | home offense vs away defense |
| `DRTG_DIFF` | Away ORtg − **Home DRtg** | away offense vs home defense (positive favours away) |
| `NET_RTG_DIFF` | (Home ORtg − Home DRtg) − (Away ORtg − Away DRtg) | home has the better net rating |
| `TS_DIFF` | Home TS% − Away TS% | home shoots more efficiently |
| `TOV_DIFF` | Away TOV% − Home TOV% | home turns it over less |
| `OREB_DIFF` | Home ORB% − Away ORB% | home rebounds better on offense |

Pace is extracted but not used as a feature.

#### Step 5: `save_features(df)`
- Writes `data/processed/features.parquet` with these columns:
  - **meta:** `GAME_DATE, SEASON_YEAR, HOME_TEAM, AWAY_TEAM, HOME_WIN`
  - **features:** the 19 features as **raw, unscaled** values. Any NaNs are left in place for the pipeline's imputer, and the current data has none.
- Game scores are not kept.

#### Dataset at a glance
| Property | Value |
|---|---|
| Games | 1,252 (79–89 per season) |
| Seasons | 2010 – 2024 (season-end year) |
| Distinct team names | 32 bref names → **30 franchises** |
| Home-win rate | **60.9 %** (the baseline any model has to beat) |

---

## 4. Model Training

**File:** `src/train.py`

### Architecture: Stacking Ensemble

```
                  ┌────────────────┐
                  │  19 raw        │
                  │  features      │
                  └───────┬────────┘
                          ▼
                  ┌────────────────┐
                  │ SimpleImputer  │  ← median, fitted per fold
                  │ StandardScaler │  ← fitted per fold
                  └───────┬────────┘
                    ┌─────┴──────┐
                    ▼            ▼
              ┌──────────┐  ┌──────────┐
              │ XGBoost  │  │ LightGBM │
              │ (tuned)  │  │ (tuned)  │
              └────┬─────┘  └────┬─────┘
                   │  P(home win) │
                   ▼             ▼
              ┌───────────────────────┐
              │  Logistic Regression  │  ← meta-learner (C=1.0)
              └──────────┬────────────┘
                         ▼
                  P(home team wins)
```

### Data loading
`load_data()` sorts by `GAME_DATE` and returns raw numpy arrays `X` (1252 × 19) and `y`. NaNs are left for the imputer.

### Leak-free preprocessing (`make_pipeline`)
Every model is wrapped as `Pipeline([("impute", SimpleImputer("median")), ("scale", StandardScaler()), ("model", …)])`. This applies to the base models in every Optuna trial and to the final stack. Because preprocessing is part of each `fit`, every `TimeSeriesSplit` fold computes its medians, means and standard deviations from **its own training games only**. Validation games never influence the transformation. The saved `model.pkl` is this whole pipeline. The old standalone `scaler.pkl` has been removed.

### Hyperparameter tuning (Optuna)
`tune_xgb` and `tune_lgbm` each run **40 trials** that maximise mean **ROC-AUC** over a 5-fold `TimeSeriesSplit`. Each fold trains on earlier games and validates on later ones.

| Parameter (Optuna name) | Range |
|---|---|
| `n_estimators` | 100 – 600 |
| `max_depth` | 3 – 8 |
| `lr` → learning_rate | 0.01 – 0.2 (log) |
| `subsample` | 0.6 – 1.0 |
| `colsample` → colsample_bytree | 0.5 – 1.0 |
| `reg_alpha` | 1e-4 – 10 (log) |

The Optuna trial names are the real estimator argument names, so `study.best_params` can be passed straight to the constructors. For params files saved before this fix, `_normalize_params()` maps the old keys `lr` and `colsample` to the new names. LightGBM is always built with `subsample_freq=1`; without it, LightGBM ignores `subsample`.

Current saved bests:
- **XGB:** `n_estimators=142, max_depth=3, learning_rate≈0.0102, subsample≈0.67, colsample_bytree≈0.59, reg_alpha≈4.45`
- **LGBM:** `n_estimators=364, max_depth=8, learning_rate≈0.0192, subsample≈0.68, colsample_bytree≈0.59, reg_alpha≈9.92`

### Stacking (`build_stack`)
- `StackingClassifier` with base estimators `("xgb", XGBClassifier)` and `("lgbm", LGBMClassifier)`.
- The meta-learner is `LogisticRegression(C=1.0, max_iter=1000)`.
- The base models' out-of-fold predictions for the meta-learner come from an inner `KFold(n_splits=5, shuffle=False)`.
- `passthrough=False`: the meta-learner sees only the two base models' probabilities.

### Evaluation (`evaluate`)
A 5-fold `TimeSeriesSplit` refits the whole stack on each fold and prints, for each fold and as a mean:
- **ROC-AUC** (primary metric)
- **Log-loss** (probability calibration)
- **F1** at a 0.5 threshold

**Latest run:**

| Fold | ROC-AUC | Log-loss | F1 |
|---|---|---|---|
| 1 | 0.644 | 0.670 | 0.762 |
| 2 | 0.663 | 0.632 | 0.773 |
| 3 | 0.718 | 0.618 | 0.780 |
| 4 | 0.671 | 0.674 | 0.704 |
| 5 | 0.595 | 0.659 | 0.705 |
| **Mean** | **0.658 ± 0.040** | **0.651** | **0.745** |

Best single-model Optuna AUCs were XGB 0.661 and LGBM 0.656. Results match the pre-fix run almost exactly: tree models are scale-invariant, so the leakage was real in principle but tiny in effect. For reference, a constant 60.9% home-win prediction has a log-loss of ≈ 0.669.

### Final fit & artifacts
The stack is refit on **all** data and saved with `joblib`:

| File | Contents |
|---|---|
| `model.pkl` | Fitted `StackingClassifier` |
| `xgb_params.pkl` | `study.best_params` for XGBoost |
| `lgbm_params.pkl` | `study.best_params` for LightGBM |

---

## 5. Prediction & Explainability

**File:** `src/predict.py`

The model pipeline is loaded once, lazily, by `_load()` into a module-level global. Paths are resolved from the file's own location, so imports work from any working directory.

### `load_team_stats()` / `get_team_stats(team_name, season_year, team_stats=None) -> dict | None`
- Reads `team_stats.parquet` (unscaled), or uses the `team_stats` DataFrame passed in. The app passes a cached copy.
- Matches on `FRANCHISE == franchise(team_name)` and the exact season. For example, *Charlotte Hornets* + 2012 returns the *Charlotte Bobcats* row.
- Returns real values `{SRS, ORTG, DRTG, TS, TOV, OREB}`, such as ORtg ≈ 111.4 and TS ≈ 0.573.
- Returns `None` if the franchise has no stats for that season or any stat is NaN. It never silently swaps in a different season.
- Uses every team in the league, not only playoff teams, so hypothetical matchups work too.

### `build_feature_vector(home_stats, away_stats) -> np.ndarray`
Rebuilds the same 19-element vector, in the same order, that `features.py` produces. The difference features are recomputed from the two stat dicts.

### `predict_matchup(home_stats, away_stats) -> (prob, raw_vec)`
Passes the raw vector to the pipeline, which imputes, scales and predicts, and returns `P(home win)`.

### `explain_prediction(home_stats, away_stats) -> pd.DataFrame`
- Takes the fitted **XGBoost** base model from `model.named_estimators_["xgb"]`.
- Runs the pipeline's preprocessing steps (`model[:-1].transform`), then `shap.TreeExplainer` on the scaled vector.
- Returns `{feature, shap_value, raw_value}` sorted by absolute SHAP value.

> SHAP only explains the XGBoost base model, not the LightGBM model or the logistic meta-learner. XGBoost's SHAP values are in **log-odds** units, not probability points.

---

## 6. Visualisation Helpers

**File:** `src/viz.py`. These are Seaborn-themed Matplotlib helpers using `BLUE=#378ADD` and `CORAL=#D85A30`.

| Function | Used by app? | Description |
|---|---|---|
| `plot_win_probability` | ✗ (the app draws its own HTML bar) | Horizontal split bar of home/away probability |
| `plot_shap_bar` | ✗ (the app draws its own dark-themed chart) | Top-N SHAP values, coloured by sign |
| `plot_calibration` | ✗ | Reliability diagram built with `calibration_curve` |
| `plot_h2h` | ✅ | Playoff head-to-head win rate per season for team A, with a 0.5 reference line |
| `plot_radar` | ✗ | 6-axis polar comparison (DRtg/TOV inverted) |

`plot_h2h` takes full team names and compares them by **franchise**, so history carries across renames (Bobcats ↔ Hornets, Hornets ↔ Pelicans). It labels the chart with nicknames and returns a placeholder figure when the teams have never met. `app.py` then recolours it for the dark theme.

---

## 7. Streamlit Front-End

**File:** `app.py`

### Startup
- Adds `src/` to `sys.path` and imports from `predict`, `viz` and, through them, `teams`.
- Two loaders are wrapped in `@st.cache_data`: `load_features()` (for H2H) and `load_teams()` (unscaled `team_stats.parquet`).
- The team list is the **30 current franchise names**, matching `TEAM_DATA`, so every team gets its logo and colour.
- The season list comes from `team_stats.parquet`, newest first. Once ingest picks up the in-progress season, you can predict current-season matchups.
- The subtitle and sidebar footer show the season range from the data instead of a hard-coded one.
- `st.set_page_config`: wide layout, 🏀 icon.

### Design system
- **Fonts:** Barlow (body) and Barlow Condensed (headings and labels), loaded from Google Fonts.
- **Theme:** dark. Surfaces are `#0d0d0d`, `#111`, `#141414`; text is `#f0f0f0`; muted text is `#555`–`#888`.
- **Accent:** `#ff6b35` orange for tabs, the button and glossary terms.
- **Team identity:** the `TEAM_DATA` dict holds 30 current franchises, each with a brand colour and a `cdn.nba.com` SVG logo. Its keys match `teams.franchise()` output. Any unknown name would fall back to `DEFAULT_LOGO` and the orange/blue default colours.
- **Chrome tweaks:** the CSS hides Streamlit's footer and decoration bar, makes the header transparent and keeps the sidebar toggle visible on mobile.

**Custom CSS classes:**

| Class | Purpose |
|---|---|
| `.app-title` / `.app-subtitle` | Page header |
| `.metric-row` / `.metric-card` / `.metric-*` | 3-column KPI grid |
| `.prob-wrap` / `.prob-teams` / `.prob-bar-*` | Win-probability split bar |
| `.section-head` | Small uppercase section dividers |
| `.stat-table` (+ `.winner` / `.loser`) | Head-to-head stat comparison |
| `.winner-banner` / `.winner-label` / `.winner-name` | Predicted-winner callout |
| `.gloss-grid` / `.gloss-card` / `.gloss-*` | Glossary cards |
| `.info-box` | Empty-state placeholder |

### Layout

```
┌──────────────────────────────────────────────────────┐
│ Sidebar                                              │
│ ├── 🏀 Playoffs / Win Predictor                      │
│ ├── [logo] Home team selectbox                       │
│ ├── [logo] Away team selectbox                       │
│ ├── Season selectbox                                 │
│ ├── "Simulate injuries"                              │
│ │   ├── ▸ <Home> adjustments: ORtg / DRtg ±15 (0.5)  │
│ │   └── ▸ <Away> adjustments: ORtg / DRtg ±15 (0.5)  │
│ ├── [RUN PREDICTION]                                 │
│ └── Model / data / features footer                   │
│                                                      │
│ Main                                                 │
│ ├── NBA Playoffs Predictor (title + subtitle)        │
│ └── Tabs                                             │
│     ├── 📊 Prediction                                │
│     │   ├── Winner banner (logo, team colour)        │
│     │   ├── Probability bar (both logos, colours, %) │
│     │   ├── Key indicators: Net Rtg / TS / SRS edge  │
│     │   ├── Head-to-head stat table (7 rows)         │
│     │   ├── SHAP chart (top 10) │ H2H history chart  │
│     │   └── ▸ Show raw model features (dataframe)    │
│     └── 📖 Stat Glossary                             │
│         ├── TV-broadcast stats (5 cards)             │
│         ├── Advanced & model stats (7 cards)         │
│         └── "A note on predictions" disclaimer       │
└──────────────────────────────────────────────────────┘
```

### Prediction flow (on **Run Prediction**)
1. If home equals away, show an error and stop.
2. Call `get_team_stats()` for both teams in the chosen season, which returns real ratings. If either returns `None`, show an error and stop.
3. Add the injury-slider offsets (±15 rating points) to the **real** `ORTG` and `DRTG`, before the single scaling step.
4. Call `predict_matchup()` to get `prob` = P(home win).
5. The winner is the home team if `prob ≥ 0.5`. Confidence is `max(prob, 1−prob)`, labelled **High** (>65%), **Moderate** (>55%) or **Toss-up**. The label is computed but not currently displayed.
6. Call `explain_prediction()` to get the SHAP table.
7. Render the banner, probability bar, KPI cards and stat table. In the table the better value is highlighted (DRtg and TOV% count lower as better).
8. Render the SHAP chart, with features renamed to plain English through `name_map` and bars coloured by the favoured team, next to `plot_h2h(df_feat, home_team, away_team)`.
9. Show the raw feature/SHAP table in an expander.

### Stat glossary
12 entries, split by a `tv` flag:
- **TV stats (5):** TS%, ORtg, DRtg, TOV%, ORB%
- **Model stats (7):** Net Rating, SRS, Net Rating Diff, SRS Diff, ORtg Diff, SHAP, Confidence. The SHAP card explains that values are in log-odds.

Each card shows a term, abbreviation, description and example.

---

## 8. Automation — GitHub Actions & Dev Container

### `daily_ingest.yml`: Daily data refresh
- **Trigger:** `cron: "0 13 * * *"` (13:00 UTC daily) or `workflow_dispatch`
- **Steps:** checkout → Python 3.11 (pip cache) → `pip install -r requirements.txt` → `python src/ingest.py --incremental` → commit `data/raw/` as `github-actions[bot]` if it changed → push.
- `--incremental` re-scrapes only the latest stored season onward, usually 1–2 seasons, and merges the results. It also picks up new seasons automatically.

### `weekly_retrain.yml`: Weekly retrain
- **Trigger:** `cron: "0 14 * * 1"` (Mondays 14:00 UTC) or `workflow_dispatch`
- **Steps:** checkout → Python 3.11 → install → `python src/features.py` → `python src/train.py` → **`python -m pytest`** → commit `data/models/` and `data/processed/` (including `team_stats.parquet`) → push.
- If any test fails against the freshly trained model, the job stops before committing, so a broken model never reaches `main`.
- Retraining runs 80 Optuna trials plus the CV evaluation, so it takes a few minutes.

### `tests.yml`: Test suite
- **Trigger:** every push and pull request, plus `workflow_dispatch`.
- **Steps:** checkout → Python 3.11 → `libgomp1` → install → `python -m pytest`.

> The ingest and retrain workflows push with `GITHUB_TOKEN`. That needs **Settings → Actions → Workflow permissions → Read and write** on the repo.

### Dev container (`.devcontainer/devcontainer.json`)
- **Image:** `mcr.microsoft.com/devcontainers/python:1-3.11-bookworm`
- **`updateContentCommand`:** installs the apt packages in `packages.txt`, then `requirements.txt` and `streamlit`.
- **`postAttachCommand`:** `streamlit run app.py --server.enableCORS false --server.enableXsrfProtection false`
- Forwards port **8501** and opens the preview automatically. Codespaces opens `README.md` and `app.py` on start.
- Extensions: Python and Pylance.

---

## 9. Tech Stack Summary

| Layer | Technology |
|---|---|
| Scraping | `requests` + `pandas.read_html` |
| Storage | Parquet (PyArrow) |
| Data wrangling | pandas 3, NumPy 2 |
| Preprocessing | scikit-learn `Pipeline` (`SimpleImputer` + `StandardScaler`), fitted per CV fold |
| Models | XGBoost 3.2, LightGBM 4.6 |
| Ensemble | scikit-learn 1.8 `StackingClassifier` + `LogisticRegression` |
| Tuning | Optuna 4.8 (TPE, 40 trials/model, ROC-AUC) |
| Explainability | SHAP 0.51 `TreeExplainer` |
| Charts | Matplotlib 3.10, Seaborn 0.13 |
| Web UI | Streamlit 1.57 |
| Persistence | joblib |
| Testing | pytest (unit tests on synthetic data, plus checks against the committed model) |
| Automation | GitHub Actions (cron jobs + test workflow) |
| Dev environment | Dev Containers / GitHub Codespaces |
| Python | 3.11 in CI and the container (the local `__pycache__` shows 3.14 also works) |

`requirements.txt` also lists packages the code never imports, such as `nba_api`, `beautifulsoup4` and `alembic`/`SQLAlchemy` (the last two come in with Optuna).

---

## 10. Data Files & Artifacts

| Path | Size | Shape | Produced by |
|---|---|---|---|
| `data/raw/bref_advanced.parquet` | ~55 KB | 450 × 32 | `ingest.py` |
| `data/raw/playoff_games.parquet` | ~16 KB | 1,252 × 6 | `ingest.py` |
| `data/processed/features.parquet` | ~69 KB | 1,252 × 24 | `features.py` |
| `data/processed/team_stats.parquet` | small | 450 × 10 (unscaled) | `features.py` |
| `data/models/model.pkl` | ~540 KB | stacking ensemble | `train.py` |
| `data/models/xgb_params.pkl` | ~125 B | dict | `train.py` |
| `data/models/lgbm_params.pkl` | ~125 B | dict | `train.py` |

All artifacts are committed, so the app runs straight after `git clone`, with no scraping or training needed.

---

## 11. Known Issues & Limitations

### Open

| # | Area | Issue | Effect |
|---|---|---|---|
| 1 | Modelling | Features are full-season team ratings, so every game in a series between the same two teams has the same features apart from the home/away flip. | The model mostly learns home-court advantage plus season strength. It has no in-series, rest or injury context. |
| 2 | Modelling | For the in-progress season, team stats are partial-season numbers. | Early-season predictions rest on small samples. |
| 3 | Repo hygiene | `FEATURE_COLS` is duplicated in three files. `app.py` has an unused `fmt()` helper. | Maintenance risk. |

### Fixed

| Was | Fix |
|---|---|
| **Double scaling.** The app read already-scaled stats from `features.parquet` and `predict_matchup` scaled them again. The UI showed z-scores, and the injury sliders worked in z-score units. | `features.py` now saves **unscaled** `team_stats.parquet`, and `get_team_stats` reads from it. Scaling happens exactly once. The UI shows real ratings, and the sliders move real rating points. |
| **Tuned params ignored.** Optuna keys `lr` and `colsample` weren't valid estimator arguments, and LightGBM `subsample` had no effect without `subsample_freq`. | The trial names are now `learning_rate` and `colsample_bytree`, with a legacy key mapper. LightGBM gets `subsample_freq=1`. The model has been retrained. |
| **`--incremental` ignored** and the season range was hard-coded to 2010–2024. | `argparse` CLI, `current_season()` default end and a safe merge that only replaces seasons that returned data. |
| **Last-word team matching** ("Hornets" matched two franchises). Renamed teams were split, and some showed the default logo. A team with no home game silently fell back to another season. | `src/teams.py` maps names to franchises. Matching is exact on franchise + season everywhere (features, prediction, H2H), and the picker lists the 30 franchises. |
| The SHAP glossary card described SHAP values as probability points. | It now explains that they are log-odds. |
| Unused imports (`CalibratedClassifierCV`, `plot_radar`). | Removed. |
| **Preprocessing leakage.** `features.py` fitted the median fill and `StandardScaler` on all games before time-series CV, so each fold's preprocessing had seen its validation games. | `features.py` saves raw features. Imputation and scaling are `Pipeline` steps in `train.py`, fitted per fold in both Optuna tuning and evaluation. `model.pkl` is the full pipeline, and `scaler.pkl` is gone. |
| No tests. | 56-test pytest suite (§14), run in CI on every push and before every automated retrain is committed. |
| `__pycache__/` and `.DS_Store` were tracked in git. | Untracked, and `.DS_Store` added to `.gitignore`. |

---

## 12. Suggested Improvements

1. **Series-level prediction:** simulate a best-of-7 from per-game probabilities, accounting for home-court order.
2. **Better features:** rest days, seed, regular-season head-to-head, recent form, player availability.
3. **Report against the baseline:** show CV AUC and accuracy next to the 60.9% "always pick home" baseline, and surface the calibration plot from `plot_calibration`.
4. **Share constants:** put `FEATURE_COLS` and the paths in `src/config.py`.

---

## 13. How to Run

```bash
# 0. Create an environment (Python 3.11 recommended)
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# 1. Launch the app (pretrained artifacts are committed)
streamlit run app.py

# --- Optional: rebuild everything from scratch ---
python src/ingest.py     # ~3 min, scrapes 2010 → current season (add --incremental to refresh)
python src/features.py   # builds features.parquet (raw) + team_stats.parquet
python src/train.py      # Optuna tuning, CV evaluation, saves model.pkl
```

Run all commands from the repo root, because paths are relative to `data/`. The app opens at `http://localhost:8501`. Pick a home team, an away team and a season, optionally adjust the injury sliders, then click **Run Prediction**.

---

## 14. Tests

```bash
python -m pytest            # whole suite, about 5 s
python -m pytest -m "not artifacts"   # skip checks that load the committed model/data
```

`pytest.ini` puts `src/` on the import path. Fixtures in `tests/conftest.py` build small synthetic tables shaped like Basketball-Reference's: mangled multi-level column names, the `*` playoff marker, a *League Average* row and the Bobcats → Hornets rename. Most tests therefore need no network and no data files.

| File | What it protects |
|---|---|
| `test_teams.py` | Name cleaning and the franchise map; the two Hornets franchises stay distinct. |
| `test_features.py` | Column mapping, including offensive rather than defensive TOV%. Exact franchise + season matching with no cross-season fallback. Every difference-feature formula. Chronological order. Raw, unscaled output with NaNs left for the imputer. |
| `test_predict.py` | `FEATURE_COLS` identical across modules. The **inference vector equals the training row** for the same matchup. `get_team_stats` returns real values and handles renames and missing data. Against the committed model: it is an impute → scale → model pipeline, probabilities are valid, the stronger team and home court are favoured, an injury never helps, and SHAP output has the right shape. |
| `test_train.py` | **Leakage guard:** after fitting on the first time-series fold, the imputer's medians and the scaler's means come only from training rows. Missing values are imputed. Tuned params (including legacy keys and LightGBM's `subsample_freq`) reach the estimators. Stack fit and predict, `evaluate` and Optuna output names. |
| `test_ingest.py` | `current_season` rollover. Incremental mode starts at the latest stored season, keeps history, replaces seasons without duplicating them, and never deletes data when a request fails. Full-scrape overwrite and CLI parsing. Network calls are stubbed. |
| `test_viz.py` | Head-to-head history spans franchise renames, doesn't mix up the Hornets, and flips correctly by perspective. |

Tests marked `artifacts` skip themselves if `model.pkl` or `team_stats.parquet` is missing.
