import pytest

from teams import clean_name, franchise, short_name


@pytest.mark.parametrize("raw, expected", [
    ("Boston Celtics*", "Boston Celtics"),
    ("  Miami Heat  ", "Miami Heat"),
    ("Utah Jazz", "Utah Jazz"),
])
def test_clean_name_strips_playoff_marker_and_space(raw, expected):
    assert clean_name(raw) == expected


@pytest.mark.parametrize("historical, current", [
    ("Charlotte Bobcats", "Charlotte Hornets"),
    ("Charlotte Bobcats*", "Charlotte Hornets"),
    ("New Orleans Hornets", "New Orleans Pelicans"),
    ("New Jersey Nets", "Brooklyn Nets"),
    ("Los Angeles Clippers", "LA Clippers"),
    ("Charlotte Hornets", "Charlotte Hornets"),
    ("Los Angeles Lakers", "Los Angeles Lakers"),
])
def test_franchise_maps_historical_names(historical, current):
    assert franchise(historical) == current


def test_hornets_names_do_not_collide():
    # The old last-word matcher treated these as the same team.
    assert franchise("New Orleans Hornets") != franchise("Charlotte Hornets")


def test_short_name():
    assert short_name("Portland Trail Blazers") == "Blazers"
    assert short_name("Charlotte Bobcats") == "Hornets"
