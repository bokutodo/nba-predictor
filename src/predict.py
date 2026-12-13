import numpy as np
import pandas as pd
import joblib
import shap

from config import FEATURE_COLS, MODELS, PROC, TEAM_STATS, feature_row
from teams import franchise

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
    stats = {short: float(row[col]) if col in row else np.nan for short, col in TEAM_STATS.items()}
    if any(np.isnan(v) for v in stats.values()):
        return None
    return stats


def build_feature_vector(home_stats: dict, away_stats: dict) -> np.ndarray:
    """Raw model inputs for a matchup, in FEATURE_COLS order (see config.FEATURE_FORMULAS)."""
    return np.array(feature_row(home_stats, away_stats), dtype=float)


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

# 2-2-1-1-1: the team with home-court advantage hosts games 1, 2, 5 and 7.
SERIES_HOSTS = ("A", "A", "B", "B", "A", "B", "A")


def series_outcomes(p_a_home: float, p_a_away: float, wins_needed: int = 4) -> dict:
    """
    Exact best-of-7 outcome probabilities for team A (home-court advantage)
    against team B, given A's chance of winning a single game at home and away.

    Returns {"a_wins": P(A wins series), "a": [P(A wins in 4), ..., in 7],
             "b": [P(B wins in 4), ..., in 7]}. Games are treated as independent.
    """
    states = {(0, 0): 1.0}
    a_in = [0.0] * wins_needed
    b_in = [0.0] * wins_needed
    for game, host in enumerate(SERIES_HOSTS):
        p = p_a_home if host == "A" else p_a_away
        nxt = {}
        for (wa, wb), q in states.items():
            for won, prob in ((True, p), (False, 1 - p)):
                s = (wa + won, wb + (not won))
                if s[0] == wins_needed:
                    a_in[game + 1 - wins_needed] += q * prob
                elif s[1] == wins_needed:
                    b_in[game + 1 - wins_needed] += q * prob
                else:
                    nxt[s] = nxt.get(s, 0.0) + q * prob
        states = nxt
    return {"a_wins": sum(a_in), "a": a_in, "b": b_in}


def predict_series(stats_a: dict, stats_b: dict) -> dict:
    """Best-of-7 forecast with team A holding home-court advantage."""
    p_a_home, _ = predict_matchup(stats_a, stats_b)
    p_b_home, _ = predict_matchup(stats_b, stats_a)
    return series_outcomes(p_a_home, 1.0 - p_b_home)
