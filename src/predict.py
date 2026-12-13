import numpy as np
import pandas as pd
import joblib
import shap
from pathlib import Path

from teams import franchise

ROOT = Path(__file__).resolve().parent.parent
MODELS = ROOT / "data" / "models"
PROC = ROOT / "data" / "processed"

FEATURE_COLS = [
    "SRS_DIFF", "ORTG_DIFF", "DRTG_DIFF",
    "NET_RTG_DIFF", "TS_DIFF", "TOV_DIFF", "OREB_DIFF",
    "HOME_SRS", "HOME_ORTG", "HOME_DRTG", "HOME_TS", "HOME_TOV", "HOME_OREB",
    "AWAY_SRS", "AWAY_ORTG", "AWAY_DRTG", "AWAY_TS", "AWAY_TOV", "AWAY_OREB",
]

_model = None  # sklearn Pipeline: impute -> scale -> StackingClassifier


def _load():
    global _model
    if _model is None:
        _model = joblib.load(MODELS / "model.pkl")


def load_team_stats() -> pd.DataFrame:
    """Unscaled per-team, per-season stats written by features.py."""
    return pd.read_parquet(PROC / "team_stats.parquet")


def get_team_stats(team_name: str, season_year: int,
                   team_stats: pd.DataFrame | None = None) -> dict | None:
    """
    Return a team's real (unscaled) season stats, matched by franchise so that
    e.g. 'Charlotte Hornets' + 2012 resolves to the Charlotte Bobcats row.
    Returns None if the team has no stats for that season.
    """
    if team_stats is None:
        team_stats = load_team_stats()

    rows = team_stats[
        (team_stats["FRANCHISE"] == franchise(team_name)) &
        (team_stats["SEASON_YEAR"] == int(season_year))
    ]
    if rows.empty:
        return None

    row = rows.iloc[-1]
    stats = {
        "SRS":  float(row["SRS"]),
        "ORTG": float(row["ORTG"]),
        "DRTG": float(row["DRTG"]),
        "TS":   float(row["TS_PCT"]),
        "TOV":  float(row["TOV_PCT"]),
        "OREB": float(row["OREB_PCT"]),
    }
    if any(np.isnan(v) for v in stats.values()):
        return None
    return stats


def build_feature_vector(home_stats: dict, away_stats: dict) -> np.ndarray:
    net_home = home_stats["ORTG"] - home_stats["DRTG"]
    net_away = away_stats["ORTG"] - away_stats["DRTG"]

    return np.array([
        home_stats["SRS"]  - away_stats["SRS"],    # SRS_DIFF
        home_stats["ORTG"] - away_stats["DRTG"],   # ORTG_DIFF
        away_stats["ORTG"] - home_stats["DRTG"],   # DRTG_DIFF
        net_home - net_away,                        # NET_RTG_DIFF
        home_stats["TS"]   - away_stats["TS"],     # TS_DIFF
        away_stats["TOV"]  - home_stats["TOV"],    # TOV_DIFF
        home_stats["OREB"] - away_stats["OREB"],   # OREB_DIFF
        home_stats["SRS"],                          # HOME_SRS
        home_stats["ORTG"],                         # HOME_ORTG
        home_stats["DRTG"],                         # HOME_DRTG
        home_stats["TS"],                           # HOME_TS
        home_stats["TOV"],                          # HOME_TOV
        home_stats["OREB"],                         # HOME_OREB
        away_stats["SRS"],                          # AWAY_SRS
        away_stats["ORTG"],                         # AWAY_ORTG
        away_stats["DRTG"],                         # AWAY_DRTG
        away_stats["TS"],                           # AWAY_TS
        away_stats["TOV"],                          # AWAY_TOV
        away_stats["OREB"],                         # AWAY_OREB
    ], dtype=float)


def predict_matchup(home_stats: dict, away_stats: dict):
    _load()
    raw_vec = build_feature_vector(home_stats, away_stats)
    prob = float(_model.predict_proba(raw_vec.reshape(1, -1))[0, 1])
    return prob, raw_vec


def explain_prediction(home_stats: dict, away_stats: dict) -> pd.DataFrame:
    _load()
    raw_vec = build_feature_vector(home_stats, away_stats)
    # Run the pipeline's preprocessing steps, then explain the XGBoost base model
    scaled = _model[:-1].transform(raw_vec.reshape(1, -1))
    xgb_model = _model[-1].named_estimators_["xgb"]

    explainer = shap.TreeExplainer(xgb_model)
    sv = explainer.shap_values(scaled)
    if isinstance(sv, list):
        sv = sv[1]

    return pd.DataFrame({
        "feature":    FEATURE_COLS,
        "shap_value": sv[0],
        "raw_value":  raw_vec,
    }).sort_values("shap_value", key=abs, ascending=False)