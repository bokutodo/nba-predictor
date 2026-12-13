import pandas as pd
import numpy as np

from config import FEATURE_COLS, PROC, RAW, TEAM_STATS, feature_row
from teams import clean_name, franchise

STAT_COLS = list(TEAM_STATS.values())   # team_stats.parquet columns the model uses


def load_raw():
    games = pd.read_parquet(RAW / "playoff_games.parquet")
    bref = pd.read_parquet(RAW / "bref_advanced.parquet")
    return games, bref


def build_team_lookup(bref: pd.DataFrame) -> pd.DataFrame:
    """
    Extract and clean the columns we need from the Basketball-Reference
    advanced stats table. Handles the mangled multi-level column headers
    that come out of pd.read_html on bref pages.
    """
    bref = bref.copy()
    bref.columns = [str(c).strip() for c in bref.columns]

    # Find each target column by searching for a keyword in the column name
    # Column names look like: 'Unnamed: 1_level_0_Team', 'Unnamed: 10_level_0_ORtg'
    def find_col(keywords):
        for col in bref.columns:
            for kw in keywords:
                if col.endswith(kw) or col == kw:
                    return col
        return None

    team_col  = find_col(["Team", "_Team"])
    srs_col   = find_col(["SRS", "_SRS"])
    ortg_col  = find_col(["ORtg", "_ORtg"])
    drtg_col  = find_col(["DRtg", "_DRtg"])
    pace_col  = find_col(["Pace", "_Pace"])
    ts_col    = find_col(["TS%", "_TS%"])
    tov_col   = find_col(["Offense Four Factors_TOV%"])
    oreb_col  = find_col(["Offense Four Factors_ORB%"])
    w_col     = find_col(["_W"])
    l_col     = find_col(["_L"])

    print(f"  Column mapping:")
    print(f"    Team  -> {team_col}")
    print(f"    SRS   -> {srs_col}")
    print(f"    ORtg  -> {ortg_col}")
    print(f"    DRtg  -> {drtg_col}")
    print(f"    TS%   -> {ts_col}")
    print(f"    TOV%  -> {tov_col}")
    print(f"    ORB%  -> {oreb_col}")
    print(f"    W / L -> {w_col} / {l_col}")

    if team_col is None:
        raise ValueError(f"Could not find Team column. Columns are:\n{bref.columns.tolist()}")

    rename = {team_col: "TEAM_NAME"}
    for src, dst in [
        (srs_col,  "SRS"),
        (ortg_col, "ORTG"),
        (drtg_col, "DRTG"),
        (pace_col, "PACE"),
        (ts_col,   "TS_PCT"),
        (tov_col,  "TOV_PCT"),
        (oreb_col, "OREB_PCT"),
        (w_col,    "W"),
        (l_col,    "L"),
    ]:
        if src is not None:
            rename[src] = dst

    bref = bref.rename(columns=rename)

    needed = ["TEAM_NAME", "SEASON_YEAR"]
    for col in ["SRS", "ORTG", "DRTG", "PACE", "TS_PCT", "TOV_PCT", "OREB_PCT", "W", "L"]:
        if col in bref.columns:
            needed.append(col)

    bref = bref[needed].copy()
    numeric = [c for c in needed if c not in ("TEAM_NAME", "SEASON_YEAR")]
    bref[numeric] = bref[numeric].apply(pd.to_numeric, errors="coerce")

    bref = bref[bref["TEAM_NAME"].notna()].copy()
    bref["TEAM_NAME"] = bref["TEAM_NAME"].map(clean_name)
    bref = bref[~bref["TEAM_NAME"].isin(["League Average", "Team", ""])].copy()
    bref = bref[~bref["TEAM_NAME"].str.match(r"^\d+$", na=False)].copy()
    bref["FRANCHISE"] = bref["TEAM_NAME"].map(franchise)
    bref["SEASON_YEAR"] = bref["SEASON_YEAR"].astype(int)
    if {"W", "L"} <= set(bref.columns):
        games_played = bref["W"] + bref["L"]
        bref["WPCT"] = (bref["W"] / games_played).where(games_played > 0)
    else:
        bref["WPCT"] = np.nan

    return bref.reset_index(drop=True)


def clean_games(games: pd.DataFrame) -> pd.DataFrame:
    """
    Standardise the playoff games table scraped from Basketball-Reference.
    Expected columns: Date, Visitor/Neutral, PTS (visitor),
                      Home/Neutral, PTS (home).
    """
    games = games.copy()
    games.columns = [str(c).strip() for c in games.columns]

    # Rename columns to standard names regardless of bref column order
    col_aliases = {
        "Date": "DATE",
        "Visitor/Neutral": "AWAY_TEAM",
        "Home/Neutral": "HOME_TEAM",
    }
    for old, new in col_aliases.items():
        if old in games.columns:
            games.rename(columns={old: new}, inplace=True)

    # PTS columns appear twice with same name — rename by position
    pts_cols = [c for c in games.columns if "PTS" in str(c).upper() or
                games.columns.tolist().count(c) > 1]

    # Safer: find numeric columns that are likely scores
    games_renamed = games.copy()
    cols = games_renamed.columns.tolist()

    # bref layout: Date | Visitor | PTS | Home | PTS | ...
    if len(cols) >= 5:
        games_renamed.columns = [
            cols[i] if cols[i] not in ("", "Unnamed: 0")
            else f"COL_{i}" for i in range(len(cols))
        ]
        # Try to identify score columns by position
        try:
            games_renamed["AWAY_PTS"] = pd.to_numeric(
                games_renamed.iloc[:, 2], errors="coerce")
            games_renamed["HOME_PTS"] = pd.to_numeric(
                games_renamed.iloc[:, 4], errors="coerce")
        except Exception:
            pass

    # Drop header rows that bref repeats mid-table
    if "DATE" in games_renamed.columns:
        games_renamed = games_renamed[
            games_renamed["DATE"].notna() &
            (games_renamed["DATE"] != "Date")
        ].copy()

    games_renamed["DATE"] = pd.to_datetime(
        games_renamed.get("DATE", pd.Series()), errors="coerce")

    return games_renamed


def match_team_name(name: str, lookup: pd.DataFrame, year: int) -> dict:
    """
    Find a team's advanced stats for a season by exact franchise match
    (handles renames such as Bobcats -> Hornets and the '*' playoff marker).
    """
    empty = {k: np.nan for k in STAT_COLS}
    if not isinstance(name, str) or pd.isna(name):
        return empty

    match = lookup[
        (lookup["FRANCHISE"] == franchise(name)) &
        (lookup["SEASON_YEAR"] == year)
    ]
    if match.empty:
        print(f"    ! no stats for '{name}' in {year}")
        return empty

    row = match.iloc[-1]
    return {k: row.get(k, np.nan) for k in STAT_COLS}


def _short(stats: dict) -> dict:
    """team_stats column names -> the short keys used by the feature formulas."""
    return {short: stats[col] for short, col in TEAM_STATS.items()}


def build_feature_rows(games: pd.DataFrame, lookup: pd.DataFrame) -> pd.DataFrame:
    """Build one feature row per playoff game."""
    rows = []
    for _, g in games.iterrows():
        year = int(g.get("SEASON_YEAR", 0))
        home = str(g.get("HOME_TEAM", ""))
        away = str(g.get("AWAY_TEAM", ""))
        home_pts = pd.to_numeric(g.get("HOME_PTS", np.nan), errors="coerce")
        away_pts = pd.to_numeric(g.get("AWAY_PTS", np.nan), errors="coerce")

        if not home or not away or home == away:
            continue
        if pd.isna(home_pts) or pd.isna(away_pts):
            continue

        ha = _short(match_team_name(home, lookup, year))
        aa = _short(match_team_name(away, lookup, year))

        rows.append({
            "GAME_DATE": g.get("DATE", pd.NaT),
            "SEASON_YEAR": year,
            "HOME_TEAM": home,
            "AWAY_TEAM": away,
            "HOME_WIN": int(home_pts > away_pts),
            "HOME_PTS": home_pts,
            "AWAY_PTS": away_pts,
            **dict(zip(FEATURE_COLS, feature_row(ha, aa))),
        })

    return pd.DataFrame(rows)


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Put games in chronological order (the features themselves come from
    config.FEATURE_FORMULAS in build_feature_rows)."""
    df = df.copy()
    df["GAME_DATE"] = pd.to_datetime(df["GAME_DATE"], errors="coerce")
    df.sort_values("GAME_DATE", inplace=True)
    df.reset_index(drop=True, inplace=True)
    return df


def save_team_stats(lookup: pd.DataFrame) -> None:
    """
    Save UNSCALED per-team, per-season stats. The app reads these at inference
    time; the model pipeline does all preprocessing.
    """
    PROC.mkdir(parents=True, exist_ok=True)
    lookup.to_parquet(PROC / "team_stats.parquet", index=False)
    print(f"  Team stats saved: data/processed/team_stats.parquet {lookup.shape}")


def save_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Save the RAW (unscaled, un-imputed) feature matrix. Imputation and scaling
    live inside the model pipeline in train.py, so they are fitted only on each
    cross-validation fold's training rows and never see future games.
    """
    meta_cols = ["GAME_DATE", "SEASON_YEAR", "HOME_TEAM", "AWAY_TEAM", "HOME_WIN"]
    df_out = df[meta_cols + FEATURE_COLS].reset_index(drop=True)
    PROC.mkdir(parents=True, exist_ok=True)
    df_out.to_parquet(PROC / "features.parquet", index=False)
    n_missing = int(df_out[FEATURE_COLS].isna().sum().sum())
    print(f"Feature matrix saved: {df_out.shape[0]} rows, {df_out.shape[1]} columns "
          f"({n_missing} missing values, imputed in the model pipeline)")
    return df_out


if __name__ == "__main__":
    print("Loading raw data...")
    games, bref = load_raw()

    print("Building team lookup from Basketball-Reference advanced stats...")
    lookup = build_team_lookup(bref)
    print(f"  Lookup table: {lookup.shape[0]} team-season rows")
    print(f"  Columns: {lookup.columns.tolist()}")
    save_team_stats(lookup)

    print("Cleaning game results...")
    games_clean = clean_games(games)
    print(f"  Games table: {games_clean.shape[0]} rows")

    print("Building feature rows...")
    df_feat = build_feature_rows(games_clean, lookup)
    print(f"  Feature rows: {len(df_feat)}")

    print("Engineering derived features...")
    df_feat = engineer_features(df_feat)

    print("Saving...")
    df_final = save_features(df_feat)

    print("\nSample:")
    print(df_final[["HOME_TEAM", "AWAY_TEAM", "SEASON_YEAR", "HOME_WIN"]].head(10))