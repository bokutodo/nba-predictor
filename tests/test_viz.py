import matplotlib.pyplot as plt
import pandas as pd
import pytest

from viz import plot_h2h


@pytest.fixture
def df_feat():
    return pd.DataFrame({
        "SEASON_YEAR": [2014, 2014, 2016, 2016],
        "HOME_TEAM": ["Miami Heat", "Charlotte Bobcats", "Charlotte Hornets", "Miami Heat"],
        "AWAY_TEAM": ["Charlotte Bobcats", "Miami Heat", "Miami Heat", "New Orleans Pelicans"],
        "HOME_WIN": [1, 0, 1, 1],
    })


def bar_heights(fig):
    return [p.get_height() for p in fig.axes[0].patches]


def test_h2h_spans_franchise_rename(df_feat):
    fig = plot_h2h(df_feat, "Charlotte Hornets", "Miami Heat")
    # 2014 (as Bobcats): lost both; 2016 (as Hornets): won 1 of 1
    assert bar_heights(fig) == [0.0, 1.0]
    assert fig.axes[0].get_title() == "Playoff H2H: Hornets vs Heat"
    plt.close(fig)


def test_h2h_does_not_mix_up_hornets_franchises(df_feat):
    fig = plot_h2h(df_feat, "New Orleans Pelicans", "Charlotte Hornets")
    assert bar_heights(fig) == []   # placeholder figure, no bars
    plt.close(fig)


def test_h2h_perspective_flips(df_feat):
    fig = plot_h2h(df_feat, "Miami Heat", "Charlotte Hornets")
    assert bar_heights(fig) == [1.0, 0.0]
    plt.close(fig)
