"""Shared fixtures: small synthetic Basketball-Reference-shaped frames."""
import pandas as pd
import pytest

# Column names as they come out of pd.read_html on bref's advanced-team table
# after ingest.py flattens the multi-level header.
BREF_COLS = {
    "team": "Unnamed: 1_level_0_Team",
    "srs": "Unnamed: 8_level_0_SRS",
    "ortg": "Unnamed: 9_level_0_ORtg",
    "drtg": "Unnamed: 10_level_0_DRtg",
    "pace": "Unnamed: 12_level_0_Pace",
    "ts": "Unnamed: 14_level_0_TS%",
    "tov": "Offense Four Factors_TOV%",
    "oreb": "Offense Four Factors_ORB%",
    "w": "Unnamed: 3_level_0_W",
    "l": "Unnamed: 4_level_0_L",
    "pw": "Unnamed: 5_level_0_PW",   # Pythagorean wins: must NOT be picked up as W
    "dtov": "Defense Four Factors_TOV%",  # must NOT be picked up as TOV%
}


def bref_row(team, year, srs, ortg, drtg, ts, tov, oreb, w=41, pace=98.0):
    c = BREF_COLS
    return {
        c["team"]: team, "SEASON_YEAR": year, c["srs"]: srs, c["ortg"]: ortg,
        c["drtg"]: drtg, c["pace"]: pace, c["ts"]: ts, c["tov"]: tov,
        c["oreb"]: oreb, c["dtov"]: 99.9, c["w"]: w, c["l"]: 82 - w, c["pw"]: 1,
    }


@pytest.fixture
def bref():
    """Two seasons of team stats, with bref quirks: '*' playoff marker,
    a League Average row, and the Bobcats -> Hornets rename."""
    return pd.DataFrame([
        bref_row("Miami Heat*", 2014, 4.15, 113.0, 107.0, 0.581, 13.2, 20.0, w=54),
        bref_row("Charlotte Bobcats*", 2014, 0.07, 104.2, 103.9, 0.533, 11.8, 22.4, w=43),
        bref_row("New Orleans Pelicans", 2014, -2.1, 106.0, 109.0, 0.540, 12.5, 25.0),
        bref_row("League Average", 2014, 0.0, 106.7, 106.7, 0.541, 13.1, 24.6),
        bref_row("Miami Heat*", 2016, 1.5, 106.6, 104.5, 0.553, 12.6, 21.0),
        bref_row("Charlotte Hornets*", 2016, 3.0, 107.1, 103.6, 0.546, 11.0, 19.5),
        bref_row("New Orleans Pelicans", 2016, -3.6, 105.4, 109.2, 0.543, 12.0, 22.0),
    ])


@pytest.fixture
def games():
    """Playoff games in the shape ingest.scrape_playoff_games writes."""
    return pd.DataFrame({
        "DATE": ["Sun, Apr 20, 2014", "Wed, Apr 23, 2014", "Sun, Apr 17, 2016"],
        "AWAY_TEAM": ["Charlotte Bobcats", "Charlotte Bobcats", "Charlotte Hornets"],
        "AWAY_PTS": [88, 98, 91],
        "HOME_TEAM": ["Miami Heat", "Miami Heat", "Miami Heat"],
        "HOME_PTS": [99, 101, 123],
        "SEASON_YEAR": [2014, 2014, 2016],
    })
