from datetime import date

import pandas as pd
import pytest

import ingest


@pytest.mark.parametrize("today, season", [
    (date(2026, 12, 13), 2027),   # season tipped off in October
    (date(2026, 10, 1), 2027),
    (date(2026, 9, 30), 2026),
    (date(2026, 6, 15), 2026),    # finals of the 2025-26 season
])
def test_current_season(today, season):
    assert ingest.current_season(today) == season


def _adv(year, tag="new"):
    return pd.DataFrame({"Team": [f"{tag}-{year}"], "SEASON_YEAR": [year]})


def _games(year, tag="new"):
    return pd.DataFrame({"DATE": [tag], "AWAY_TEAM": ["A"], "AWAY_PTS": [1],
                         "HOME_TEAM": ["B"], "HOME_PTS": [2], "SEASON_YEAR": [year]})


@pytest.fixture
def raw_dir(tmp_path, monkeypatch):
    """Existing raw files for 2010–2024, a temp RAW dir, and no sleeping."""
    pd.concat([_adv(y, "old") for y in range(2010, 2025)]).to_parquet(
        tmp_path / "bref_advanced.parquet", index=False)
    pd.concat([_games(y, "old") for y in range(2010, 2025)]).to_parquet(
        tmp_path / "playoff_games.parquet", index=False)
    monkeypatch.setattr(ingest, "RAW", tmp_path)
    monkeypatch.setattr(ingest.time, "sleep", lambda s: None)
    return tmp_path


@pytest.fixture
def scraped(monkeypatch):
    """Stub the network scrapers; record which seasons were requested."""
    calls = []

    def adv(year):
        calls.append(year)
        if year == 2026:
            raise RuntimeError("simulated network failure")
        return _adv(year)

    def games(year):
        if year == 2027:
            raise RuntimeError("404: playoffs not started")
        return _games(year)

    monkeypatch.setattr(ingest, "scrape_advanced_stats", adv)
    monkeypatch.setattr(ingest, "scrape_playoff_games", games)
    return calls


def test_incremental_starts_at_latest_stored_season(raw_dir, scraped):
    ingest.fetch_all(end=2027, incremental=True)
    assert scraped == [2024, 2025, 2026, 2027]


def test_incremental_merges_and_keeps_history(raw_dir, scraped):
    ingest.fetch_all(end=2027, incremental=True)
    adv = pd.read_parquet(raw_dir / "bref_advanced.parquet")
    by_year = adv.set_index("SEASON_YEAR")["Team"]

    assert by_year[2010] == "old-2010"          # untouched history
    assert by_year[2024] == "new-2024"          # latest stored season refreshed
    assert by_year[2027] == "new-2027"          # current season added
    assert adv["SEASON_YEAR"].is_unique         # replaced, not duplicated


def test_failed_season_does_not_delete_data(raw_dir, scraped):
    ingest.fetch_all(end=2027, incremental=True)
    adv = pd.read_parquet(raw_dir / "bref_advanced.parquet")
    games = pd.read_parquet(raw_dir / "playoff_games.parquet")
    assert 2026 not in set(adv.SEASON_YEAR)      # failed, nothing to add
    assert 2027 not in set(games.SEASON_YEAR)    # no playoffs yet
    assert set(range(2010, 2025)) <= set(games.SEASON_YEAR)


def test_full_scrape_overwrites(raw_dir, scraped):
    ingest.fetch_all(start=2020, end=2021, incremental=False)
    adv = pd.read_parquet(raw_dir / "bref_advanced.parquet")
    assert sorted(adv.SEASON_YEAR) == [2020, 2021]


def test_no_data_leaves_existing_file(raw_dir, monkeypatch):
    monkeypatch.setattr(ingest, "scrape_advanced_stats", lambda y: pd.DataFrame())
    monkeypatch.setattr(ingest, "scrape_playoff_games", lambda y: pd.DataFrame())
    before = pd.read_parquet(raw_dir / "bref_advanced.parquet")
    ingest.fetch_all(start=2010, end=2011, incremental=False)
    pd.testing.assert_frame_equal(before, pd.read_parquet(raw_dir / "bref_advanced.parquet"))


def test_parse_args(monkeypatch):
    monkeypatch.setattr("sys.argv", ["ingest.py", "--incremental", "--start", "2015"])
    args = ingest.parse_args()
    assert args.incremental and args.start == 2015 and args.end is None
