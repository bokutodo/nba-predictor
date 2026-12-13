from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.pipeline import Pipeline

import features
import predict
import train
from features import build_feature_rows, build_team_lookup, clean_games, engineer_features
from predict import build_feature_vector, get_team_stats

ROOT = Path(__file__).resolve().parent.parent
HAS_ARTIFACTS = (ROOT / "data/models/model.pkl").exists() and \
                (ROOT / "data/processed/team_stats.parquet").exists()
needs_artifacts = pytest.mark.skipif(not HAS_ARTIFACTS, reason="model/data artifacts missing")


def test_feature_columns_identical_across_modules():
    import config
    import export_web
    assert (features.FEATURE_COLS == train.FEATURE_COLS == predict.FEATURE_COLS
            == export_web.FEATURE_COLS == config.FEATURE_COLS)
    assert len(config.FEATURE_COLS) == 22
    assert len(set(config.FEATURE_COLS)) == 22


def test_inference_vector_matches_training_features(games, bref):
    """The vector predict.py builds must equal the row features.py builds for
    the same matchup, in the same column order: otherwise the model sees
    different inputs at inference than it was trained on."""
    lookup = build_team_lookup(bref)
    row = engineer_features(build_feature_rows(clean_games(games), lookup)).iloc[0]

    def stats(team):
        r = lookup[(lookup.TEAM_NAME == team) & (lookup.SEASON_YEAR == 2014)].iloc[0]
        return {"SRS": r.SRS, "ORTG": r.ORTG, "DRTG": r.DRTG,
                "TS": r.TS_PCT, "TOV": r.TOV_PCT, "OREB": r.OREB_PCT, "WPCT": r.WPCT}

    vec = build_feature_vector(stats("Miami Heat"), stats("Charlotte Bobcats"))
    np.testing.assert_allclose(vec, row[features.FEATURE_COLS].astype(float).values)


# ── get_team_stats ────────────────────────────────────────────────────────────

@pytest.fixture
def team_stats(bref):
    return build_team_lookup(bref)


def test_get_team_stats_returns_real_values(team_stats):
    s = get_team_stats("Miami Heat", 2014, team_stats)
    assert s == pytest.approx({"SRS": 4.15, "ORTG": 113.0, "DRTG": 107.0,
                               "TS": 0.581, "TOV": 13.2, "OREB": 20.0, "WPCT": 54 / 82})


def test_get_team_stats_resolves_renamed_franchise(team_stats):
    assert get_team_stats("Charlotte Hornets", 2014, team_stats)["SRS"] == pytest.approx(0.07)


def test_get_team_stats_missing_season_returns_none(team_stats):
    assert get_team_stats("Miami Heat", 2015, team_stats) is None


def test_get_team_stats_nan_returns_none(team_stats):
    team_stats.loc[team_stats.TEAM_NAME == "Miami Heat", "ORTG"] = np.nan
    assert get_team_stats("Miami Heat", 2014, team_stats) is None


# ── saved model (integration) ─────────────────────────────────────────────────

@pytest.fixture
def real_stats():
    ts = predict.load_team_stats()
    season = int(ts.SEASON_YEAR.max())
    by_srs = ts[ts.SEASON_YEAR == season].sort_values("SRS")
    strong, weak = by_srs.iloc[-1].FRANCHISE, by_srs.iloc[0].FRANCHISE
    return (get_team_stats(strong, season, ts), get_team_stats(weak, season, ts))


@needs_artifacts
@pytest.mark.artifacts
def test_saved_model_is_leak_free_pipeline():
    predict._model = None
    predict._load()
    m = predict._model
    assert isinstance(m, Pipeline)
    assert [name for name, _ in m.steps] == ["impute", "scale", "model"]
    assert not (ROOT / "data/models/scaler.pkl").exists()


@needs_artifacts
@pytest.mark.artifacts
def test_predict_matchup_probability_and_raw_vector(real_stats):
    strong, weak = real_stats
    prob, raw = predict.predict_matchup(strong, weak)
    assert 0.0 < prob < 1.0
    assert raw[predict.FEATURE_COLS.index("HOME_ORTG")] == pytest.approx(strong["ORTG"])


@needs_artifacts
@pytest.mark.artifacts
def test_model_sanity_strength_and_home_court(real_stats):
    strong, weak = real_stats
    p_strong_home, _ = predict.predict_matchup(strong, weak)
    p_weak_home, _ = predict.predict_matchup(weak, strong)
    assert p_strong_home > 0.5
    assert p_strong_home > p_weak_home


@needs_artifacts
@pytest.mark.artifacts
def test_injury_adjustment_lowers_win_probability(real_stats):
    strong, weak = real_stats
    base, _ = predict.predict_matchup(strong, weak)
    hurt = dict(strong, ORTG=strong["ORTG"] - 10, DRTG=strong["DRTG"] + 10)
    worse, _ = predict.predict_matchup(hurt, weak)
    assert worse <= base


@needs_artifacts
@pytest.mark.artifacts
def test_explain_prediction_shape(real_stats):
    df = predict.explain_prediction(*real_stats)
    assert list(df.columns) == ["feature", "shap_value", "raw_value"]
    assert sorted(df.feature) == sorted(predict.FEATURE_COLS)
    assert df.shap_value.abs().is_monotonic_decreasing
