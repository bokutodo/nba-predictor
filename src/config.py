"""
Shared constants: paths, the model's features and their display labels.

Every other module imports from here, so the feature list and formulas exist
once on the Python side. web/js/model.js mirrors FEATURE_FORMULAS by name;
tests/test_web.py checks the two agree.
"""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw"
PROC = ROOT / "data" / "processed"
MODELS = ROOT / "data" / "models"
WEB_DATA = ROOT / "web" / "data"

# Team-season stats used by the model: short key -> team_stats.parquet column.
TEAM_STATS = {
    "SRS": "SRS",
    "ORTG": "ORTG",
    "DRTG": "DRTG",
    "TS": "TS_PCT",
    "TOV": "TOV_PCT",
    "OREB": "OREB_PCT",
    "WPCT": "WPCT",
}

# Each feature as a function of the home (h) and away (a) team's stats.
# Positive differences favour the home team, except where noted.
FEATURE_FORMULAS = {
    "SRS_DIFF":     lambda h, a: h["SRS"] - a["SRS"],
    "ORTG_DIFF":    lambda h, a: h["ORTG"] - a["DRTG"],    # home offence vs away defence
    "DRTG_DIFF":    lambda h, a: a["ORTG"] - h["DRTG"],    # away offence vs home defence (positive favours away)
    "NET_RTG_DIFF": lambda h, a: (h["ORTG"] - h["DRTG"]) - (a["ORTG"] - a["DRTG"]),
    "TS_DIFF":      lambda h, a: h["TS"] - a["TS"],
    "TOV_DIFF":     lambda h, a: a["TOV"] - h["TOV"],
    "OREB_DIFF":    lambda h, a: h["OREB"] - a["OREB"],
    "WPCT_DIFF":    lambda h, a: h["WPCT"] - a["WPCT"],
    **{f"HOME_{k}": (lambda k: lambda h, a: h[k])(k) for k in TEAM_STATS},
    **{f"AWAY_{k}": (lambda k: lambda h, a: a[k])(k) for k in TEAM_STATS},
}

FEATURE_COLS = list(FEATURE_FORMULAS)

FEATURE_LABELS = {
    "SRS_DIFF": "Overall strength gap",
    "ORTG_DIFF": "Home offense vs away defense",
    "DRTG_DIFF": "Away offense vs home defense",
    "NET_RTG_DIFF": "Net rating difference",
    "TS_DIFF": "Shooting efficiency edge",
    "TOV_DIFF": "Turnover advantage",
    "OREB_DIFF": "Offensive rebounding edge",
    "WPCT_DIFF": "Regular-season record gap",
    "HOME_SRS": "Home overall rating (SRS)",
    "HOME_ORTG": "Home offensive rating",
    "HOME_DRTG": "Home defensive rating",
    "HOME_TS": "Home true shooting %",
    "HOME_TOV": "Home turnover rate",
    "HOME_OREB": "Home off. rebound %",
    "HOME_WPCT": "Home win %",
    "AWAY_SRS": "Away overall rating (SRS)",
    "AWAY_ORTG": "Away offensive rating",
    "AWAY_DRTG": "Away defensive rating",
    "AWAY_TS": "Away true shooting %",
    "AWAY_TOV": "Away turnover rate",
    "AWAY_OREB": "Away off. rebound %",
    "AWAY_WPCT": "Away win %",
}
assert set(FEATURE_LABELS) == set(FEATURE_COLS)


def feature_row(home: dict, away: dict) -> list[float]:
    """Feature values in FEATURE_COLS order, from two dicts keyed like TEAM_STATS."""
    return [float(FEATURE_FORMULAS[name](home, away)) for name in FEATURE_COLS]
