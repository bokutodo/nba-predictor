"""
Export the trained model and data as static JSON for the web frontend (web/).

The site runs the model in the browser, so it needs no server. This script
turns the fitted scikit-learn pipeline into plain arrays:

    raw features -> median impute -> standardise
                 -> XGBoost trees  -> P(xgb)  ┐
                 -> LightGBM trees -> P(lgbm) ┴-> logistic meta-learner -> P(home win)

Before writing anything it re-implements that maths in Python from the
exported JSON and checks it reproduces model.predict_proba on every training
game, so a bad export fails the pipeline instead of reaching the website.

Writes web/data/{model,teams,h2h,meta}.json.
"""
import json
import math
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from config import FEATURE_COLS, FEATURE_LABELS, MODELS, PROC, ROOT, TEAM_STATS
from config import WEB_DATA as OUT
from teams import franchise

LEAF = -1


# ── Tree export ──────────────────────────────────────────────────────────────

def _feature_index(name: str) -> int:
    """XGBoost names features 'f0', 'f1', ... when trained on a numpy array."""
    if name in FEATURE_COLS:
        return FEATURE_COLS.index(name)
    return int(name.lstrip("f"))


def export_xgb_tree(dump: dict) -> dict:
    """Flatten one XGBoost JSON tree into parallel arrays indexed by node id.
    Split rule: go to `l` ("yes") if x < t, else `r`; NaN goes to `m`."""
    nodes = {}

    def walk(n):
        nodes[n["nodeid"]] = n
        for c in n.get("children", []):
            walk(c)

    walk(dump)
    size = max(nodes) + 1
    t = {k: [0] * size for k in ("f", "t", "l", "r", "m", "v", "c")}
    for i, n in nodes.items():
        t["c"][i] = n["cover"]
        if "leaf" in n:
            t["f"][i] = LEAF
            t["v"][i] = n["leaf"]
        else:
            t["f"][i] = _feature_index(n["split"])
            t["t"][i] = n["split_condition"]
            t["l"][i], t["r"][i], t["m"][i] = n["yes"], n["no"], n["missing"]
    return t


def export_lgbm_tree(structure: dict) -> dict:
    """Flatten one LightGBM tree (depth-first ids).
    Split rule: go to `l` if x <= t, else `r`; missing values follow `dl`."""
    t = {k: [] for k in ("f", "t", "l", "r", "dl", "mt", "v")}

    def add(n) -> int:
        i = len(t["f"])
        for k in t:
            t[k].append(0)
        if "leaf_value" in n:
            t["f"][i] = LEAF
            t["v"][i] = n["leaf_value"]
            return i
        assert n["decision_type"] == "<=", "categorical splits are not supported"
        t["f"][i] = n["split_feature"]
        t["t"][i] = n["threshold"]
        t["dl"][i] = 1 if n["default_left"] else 0
        t["mt"][i] = {"None": 0, "Zero": 1, "NaN": 2}[n["missing_type"]]
        t["l"][i] = add(n["left_child"])
        t["r"][i] = add(n["right_child"])
        return i

    add(structure)
    return t


# ── Python reference evaluator (mirrors web/js/model.js) ─────────────────────

def _f32(x: float) -> float:
    return float(np.float32(x))


def xgb_leaf_sum(trees: list, x: np.ndarray) -> float:
    total = 0.0
    for t in trees:
        i = 0
        while t["f"][i] != LEAF:
            v = x[t["f"][i]]
            if math.isnan(v):
                i = t["m"][i]
            else:
                i = t["l"][i] if _f32(v) < _f32(t["t"][i]) else t["r"][i]
        total += t["v"][i]
    return total


def lgbm_leaf_sum(trees: list, x: np.ndarray) -> float:
    total = 0.0
    for t in trees:
        i = 0
        while t["f"][i] != LEAF:
            v = x[t["f"][i]]
            mt = t["mt"][i]
            if math.isnan(v) and mt != 2:
                v = 0.0
            missing = (mt == 1 and abs(v) <= 1e-35) or (mt == 2 and math.isnan(v))
            if missing:
                i = t["l"][i] if t["dl"][i] else t["r"][i]
            else:
                i = t["l"][i] if v <= t["t"][i] else t["r"][i]
        total += t["v"][i]
    return total


def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-z))


def reference_predict(model_json: dict, X_raw: np.ndarray) -> np.ndarray:
    imp = np.array(model_json["impute"])
    X = np.where(np.isnan(X_raw), imp, X_raw)
    Z = (X - np.array(model_json["mean"])) / np.array(model_json["scale"])
    out = []
    for z in Z:
        p_x = sigmoid(model_json["xgb"]["base_margin"] + xgb_leaf_sum(model_json["xgb"]["trees"], z))
        p_l = sigmoid(lgbm_leaf_sum(model_json["lgbm"]["trees"], z))
        w = model_json["meta"]["coef"]
        out.append(sigmoid(model_json["meta"]["intercept"] + w[0] * p_x + w[1] * p_l))
    return np.array(out)


# ── Builders ─────────────────────────────────────────────────────────────────

def build_model_json(pipeline, X_check: np.ndarray) -> dict:
    imputer, scaler, stack = pipeline["impute"], pipeline["scale"], pipeline[-1]
    assert list(stack.stack_method_) == ["predict_proba", "predict_proba"]
    assert list(stack.classes_) == [0, 1]
    xgb, lgbm = stack.named_estimators_["xgb"], stack.named_estimators_["lgbm"]
    meta = stack.final_estimator_

    booster = xgb.get_booster()
    xgb_trees = [export_xgb_tree(json.loads(s))
                 for s in booster.get_dump(dump_format="json", with_stats=True)]
    lgbm_dump = lgbm.booster_.dump_model()
    assert lgbm_dump["num_tree_per_iteration"] == 1
    lgbm_trees = [export_lgbm_tree(ti["tree_structure"]) for ti in lgbm_dump["tree_info"]]

    # XGBoost's base score (as a margin) is the gap between its raw margin and
    # the summed leaves; measure it rather than parse version-specific config.
    Z = scaler.transform(imputer.transform(X_check))
    import xgboost
    margins = booster.predict(xgboost.DMatrix(Z), output_margin=True)
    leaf_sums = np.array([xgb_leaf_sum(xgb_trees, z) for z in Z])
    base = margins - leaf_sums
    assert np.ptp(base) < 1e-4, "XGBoost base margin is not constant"

    return {
        "version": 1,
        "features": FEATURE_COLS,
        "labels": [FEATURE_LABELS[f] for f in FEATURE_COLS],
        "impute": imputer.statistics_.tolist(),
        "mean": scaler.mean_.tolist(),
        "scale": scaler.scale_.tolist(),
        "xgb": {"base_margin": float(np.median(base)), "trees": xgb_trees},
        "lgbm": {"trees": lgbm_trees},
        "meta": {"coef": meta.coef_[0].tolist(), "intercept": float(meta.intercept_[0])},
    }


def build_teams_json(team_stats: pd.DataFrame) -> dict:
    seasons = {}
    for season, grp in team_stats.groupby("SEASON_YEAR"):
        teams = {}
        for _, r in grp.iterrows():
            stats = {short: r.get(col, np.nan) for short, col in TEAM_STATS.items()}
            if any(pd.isna(v) for v in stats.values()):
                continue
            record = {k: int(r[k]) for k in ("W", "L") if k in r and pd.notna(r[k])}
            teams[r.FRANCHISE] = {"name": r.TEAM_NAME, **record,
                                  **{k: round(float(v), 4) for k, v in stats.items()}}
        seasons[str(int(season))] = teams
    return {"seasons": seasons}


def build_h2h_json(df_feat: pd.DataFrame) -> dict:
    """Every playoff game as [season, home franchise, away franchise, home win]."""
    games = [[int(r.SEASON_YEAR), franchise(r.HOME_TEAM), franchise(r.AWAY_TEAM), int(r.HOME_WIN)]
             for r in df_feat.itertuples()]
    return {"games": games}


def live_results(pipeline, df_feat: pd.DataFrame, metrics: dict | None) -> dict | None:
    """How the current model did on games played after its training data ended
    (the daily refresh adds them; the Monday retrain then learns from them)."""
    cutoff = (metrics or {}).get("last_game_date")
    if not cutoff:
        return None
    new = df_feat[pd.to_datetime(df_feat["GAME_DATE"]) > pd.Timestamp(cutoff)]
    out = {"since": cutoff, "n": int(len(new))}
    if len(new):
        p = pipeline.predict_proba(new[FEATURE_COLS].to_numpy(dtype=float))[:, 1]
        y = new["HOME_WIN"].to_numpy()
        out.update(accuracy=round(float(((p >= 0.5) == y).mean()), 4),
                   baseline_accuracy=round(float(y.mean()), 4))
    return out


def build_meta_json(df_feat: pd.DataFrame, team_stats: pd.DataFrame, pipeline=None) -> dict:
    metrics_path = MODELS / "metrics.json"
    metrics = json.loads(metrics_path.read_text()) if metrics_path.exists() else None
    model_time = datetime.fromtimestamp((MODELS / "model.pkl").stat().st_mtime, timezone.utc)
    return {
        "exported_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "model_trained_at": (metrics or {}).get("trained_at") or model_time.isoformat(timespec="seconds"),
        "metrics": metrics,
        "n_games": int(len(df_feat)),
        "home_win_rate": round(float(df_feat["HOME_WIN"].mean()), 4),
        "game_seasons": [int(df_feat.SEASON_YEAR.min()), int(df_feat.SEASON_YEAR.max())],
        "stat_seasons": [int(team_stats.SEASON_YEAR.min()), int(team_stats.SEASON_YEAR.max())],
        "live": live_results(pipeline, df_feat, metrics) if pipeline is not None else None,
    }


def export(out_dir: Path = OUT) -> dict:
    pipeline = joblib.load(MODELS / "model.pkl")
    df_feat = pd.read_parquet(PROC / "features.parquet")
    team_stats = pd.read_parquet(PROC / "team_stats.parquet")
    X = df_feat[FEATURE_COLS].to_numpy(dtype=float)

    model_json = build_model_json(pipeline, X)

    # Gate: the exported maths must reproduce the real model on every game.
    expected = pipeline.predict_proba(X)[:, 1]
    got = reference_predict(model_json, X)
    worst = float(np.max(np.abs(expected - got)))
    if worst > 1e-5:
        raise SystemExit(f"Export check failed: max |Δp| = {worst:.2e}")
    print(f"Export check passed on {len(X)} games (max |Δp| = {worst:.1e})")

    out_dir.mkdir(parents=True, exist_ok=True)
    files = {
        "model.json": model_json,
        "teams.json": build_teams_json(team_stats),
        "h2h.json": build_h2h_json(df_feat),
        "meta.json": build_meta_json(df_feat, team_stats, pipeline),
    }
    for name, obj in files.items():
        path = out_dir / name
        path.write_text(json.dumps(obj, separators=(",", ":")))
        print(f"  wrote {path.relative_to(ROOT)} ({path.stat().st_size / 1024:.0f} KB)")
    return files


if __name__ == "__main__":
    export()
