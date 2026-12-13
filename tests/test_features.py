import numpy as np
import pandas as pd
import pytest

import features
from features import (
    FEATURE_COLS, build_feature_rows, build_team_lookup, clean_games,
    engineer_features, match_team_name, save_features, save_team_stats,
)


@pytest.fixture
def lookup(bref):
    return build_team_lookup(bref)


@pytest.fixture
def feat(games, lookup):
    return engineer_features(build_feature_rows(clean_games(games), lookup))


# ── build_team_lookup ─────────────────────────────────────────────────────────

def test_lookup_maps_columns_and_cleans_names(lookup):
    assert {"TEAM_NAME", "FRANCHISE", "SEASON_YEAR", "SRS", "ORTG", "DRTG",
            "TS_PCT", "TOV_PCT", "OREB_PCT"} <= set(lookup.columns)
    assert not lookup["TEAM_NAME"].str.endswith("*").any()
    assert "League Average" not in set(lookup["TEAM_NAME"])
    assert len(lookup) == 6


def test_lookup_uses_offensive_four_factors_not_defensive(lookup):
    heat = lookup[(lookup.TEAM_NAME == "Miami Heat") & (lookup.SEASON_YEAR == 2014)].iloc[0]
    assert heat["TOV_PCT"] == pytest.approx(13.2)   # not the 99.9 defensive value
    assert heat["OREB_PCT"] == pytest.approx(20.0)


def test_lookup_derives_win_pct_from_w_and_l(lookup):
    heat = lookup[(lookup.TEAM_NAME == "Miami Heat") & (lookup.SEASON_YEAR == 2014)].iloc[0]
    assert (heat["W"], heat["L"]) == (54, 28)          # W, not Pythagorean wins
    assert heat["WPCT"] == pytest.approx(54 / 82)


def test_lookup_adds_franchise(lookup):
    bobcats = lookup[lookup.TEAM_NAME == "Charlotte Bobcats"].iloc[0]
    assert bobcats["FRANCHISE"] == "Charlotte Hornets"


# ── match_team_name ───────────────────────────────────────────────────────────

def test_match_is_exact_on_franchise_and_season(lookup):
    s14 = match_team_name("Charlotte Bobcats", lookup, 2014)
    s16 = match_team_name("Charlotte Hornets", lookup, 2016)
    assert s14["SRS"] == pytest.approx(0.07)
    assert s16["SRS"] == pytest.approx(3.0)


def test_match_does_not_fall_back_to_other_seasons(lookup):
    assert np.isnan(match_team_name("Miami Heat", lookup, 2015)["SRS"])


def test_match_unknown_team_returns_nan(lookup):
    assert all(np.isnan(v) for v in match_team_name("Seattle Storm", lookup, 2014).values())


# ── build_feature_rows / engineer_features ────────────────────────────────────

def test_one_row_per_game_with_label(feat):
    assert len(feat) == 3
    assert feat["HOME_WIN"].tolist() == [1, 1, 1]
    assert set(FEATURE_COLS) <= set(feat.columns)
    assert not feat[FEATURE_COLS].isna().any().any()


def test_difference_feature_formulas(feat):
    r = feat.iloc[0]   # Heat (home) vs Bobcats (away), 2014
    h = dict(SRS=4.15, ORTG=113.0, DRTG=107.0, TS=0.581, TOV=13.2, OREB=20.0, WPCT=54 / 82)
    a = dict(SRS=0.07, ORTG=104.2, DRTG=103.9, TS=0.533, TOV=11.8, OREB=22.4, WPCT=43 / 82)
    assert r["SRS_DIFF"] == pytest.approx(h["SRS"] - a["SRS"])
    assert r["ORTG_DIFF"] == pytest.approx(h["ORTG"] - a["DRTG"])
    assert r["DRTG_DIFF"] == pytest.approx(a["ORTG"] - h["DRTG"])
    assert r["NET_RTG_DIFF"] == pytest.approx((h["ORTG"] - h["DRTG"]) - (a["ORTG"] - a["DRTG"]))
    assert r["TS_DIFF"] == pytest.approx(h["TS"] - a["TS"])
    assert r["TOV_DIFF"] == pytest.approx(a["TOV"] - h["TOV"])
    assert r["OREB_DIFF"] == pytest.approx(h["OREB"] - a["OREB"])
    assert r["WPCT_DIFF"] == pytest.approx(h["WPCT"] - a["WPCT"])
    for k in h:
        assert r[f"HOME_{k}"] == pytest.approx(h[k])
        assert r[f"AWAY_{k}"] == pytest.approx(a[k])


def test_rows_sorted_chronologically(feat):
    assert feat["GAME_DATE"].is_monotonic_increasing


def test_games_with_missing_scores_are_dropped(games, lookup):
    games.loc[0, "HOME_PTS"] = np.nan
    rows = build_feature_rows(clean_games(games), lookup)
    assert len(rows) == 2


# ── saving ────────────────────────────────────────────────────────────────────

def test_save_features_keeps_raw_values_and_nans(feat, tmp_path, monkeypatch):
    monkeypatch.setattr(features, "PROC", tmp_path)
    feat = feat.copy()
    feat.loc[0, "HOME_TS"] = np.nan
    save_features(feat)
    out = pd.read_parquet(tmp_path / "features.parquet")

    assert list(out.columns) == ["GAME_DATE", "SEASON_YEAR", "HOME_TEAM",
                                 "AWAY_TEAM", "HOME_WIN"] + FEATURE_COLS
    # Not standardised: real ratings, and NaN left for the pipeline's imputer
    assert out["HOME_ORTG"].iloc[0] == pytest.approx(113.0)
    assert np.isnan(out["HOME_TS"].iloc[0])


def test_save_team_stats_unscaled(lookup, tmp_path, monkeypatch):
    monkeypatch.setattr(features, "PROC", tmp_path)
    save_team_stats(lookup)
    out = pd.read_parquet(tmp_path / "team_stats.parquet")
    assert out["ORTG"].between(90, 130).all()
