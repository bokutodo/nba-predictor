"""Tests for the static-site export (src/export_web.py) and the in-browser model (web/js/model.js).

The site runs the model in JavaScript, so these check that the exported JSON
and model.js reproduce the scikit-learn pipeline and shap.TreeExplainer.
The JavaScript tests need Node.js and skip without it.
"""
import json
import math
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import export_web
from export_web import (FEATURE_COLS, build_h2h_json, build_model_json, build_teams_json,
                        reference_predict)
from predict import series_outcomes
from train import build_stack

ROOT = Path(__file__).resolve().parent.parent
MODEL_JS = ROOT / "web" / "js" / "model.js"
WEB_DATA = ROOT / "web" / "data"


def _node():
    return shutil.which("node") or (
        str(Path(sys.executable).parent / "node") if (Path(sys.executable).parent / "node").exists() else None)


def run_js(code: str, payload) -> object:
    node = _node()
    if node is None:
        pytest.skip("Node.js not installed")
    script = f"const M = require({json.dumps(str(MODEL_JS))});\n" \
             "const input = JSON.parse(require('fs').readFileSync(0, 'utf8'));\n" + code
    out = subprocess.run([node, "-e", script], input=json.dumps(payload),
                         capture_output=True, text=True, check=True)
    return json.loads(out.stdout)


@pytest.fixture(scope="module")
def tiny_model():
    """A small stack, same construction as train.py, fitted on synthetic data with gaps."""
    rng = np.random.default_rng(0)
    X = rng.normal(size=(300, len(FEATURE_COLS)))
    y = (X[:, 0] + 0.5 * X[:, 4] + rng.normal(scale=0.8, size=300) > 0).astype(int)
    X[rng.random(X.shape) < 0.03] = np.nan
    pipe = build_stack({"n_estimators": 25, "max_depth": 3, "learning_rate": 0.2},
                       {"n_estimators": 25, "num_leaves": 7, "learning_rate": 0.2,
                        "min_child_samples": 5})
    pipe.fit(X, y)
    return pipe, X, build_model_json(pipe, X)


def _jsonable(X):
    return [[None if math.isnan(v) else float(v) for v in row] for row in X]


# ── Export ───────────────────────────────────────────────────────────────────

def test_model_json_structure(tiny_model):
    _, _, mj = tiny_model
    assert mj["features"] == FEATURE_COLS
    assert len(mj["labels"]) == len(FEATURE_COLS) and all(mj["labels"])
    assert len(mj["impute"]) == len(mj["mean"]) == len(mj["scale"]) == len(FEATURE_COLS)
    assert len(mj["xgb"]["trees"]) == 25 and len(mj["lgbm"]["trees"]) == 25
    assert len(mj["meta"]["coef"]) == 2
    json.dumps(mj, allow_nan=False)  # must be valid JSON for the browser


def test_reference_predict_matches_pipeline(tiny_model):
    pipe, X, mj = tiny_model
    np.testing.assert_allclose(reference_predict(mj, X), pipe.predict_proba(X)[:, 1], atol=1e-6)


def test_build_teams_json_skips_incomplete_rows():
    ts = pd.DataFrame({
        "SEASON_YEAR": [2024, 2024], "FRANCHISE": ["Boston Celtics", "Utah Jazz"],
        "TEAM_NAME": ["Boston Celtics", "Utah Jazz"], "SRS": [10.75, np.nan],
        "ORTG": [123.2, 110.0], "DRTG": [111.6, 119.0], "TS_PCT": [0.609, 0.56],
        "TOV_PCT": [10.8, 13.0], "OREB_PCT": [24.9, 26.0],
        "W": [64, 31], "L": [18, 51], "WPCT": [64 / 82, 31 / 82],
    })
    seasons = build_teams_json(ts)["seasons"]
    assert list(seasons) == ["2024"]
    assert seasons["2024"] == {"Boston Celtics": {"name": "Boston Celtics", "W": 64, "L": 18,
                                                  "SRS": 10.75, "ORTG": 123.2, "DRTG": 111.6,
                                                  "TS": 0.609, "TOV": 10.8, "OREB": 24.9,
                                                  "WPCT": round(64 / 82, 4)}}


def test_build_h2h_json_uses_franchise_names():
    df = pd.DataFrame({"SEASON_YEAR": [2014], "HOME_TEAM": ["Miami Heat"],
                       "AWAY_TEAM": ["Charlotte Bobcats"], "HOME_WIN": [1]})
    assert build_h2h_json(df) == {"games": [[2014, "Miami Heat", "Charlotte Hornets", 1]]}


# ── JavaScript model ─────────────────────────────────────────────────────────

def test_js_predictions_match_python(tiny_model):
    pipe, X, mj = tiny_model
    got = run_js("console.log(JSON.stringify(input.X.map(r => M.predictRaw(input.model, r).prob)));",
                 {"model": mj, "X": _jsonable(X[:80])})
    np.testing.assert_allclose(got, pipe.predict_proba(X[:80])[:, 1], atol=1e-6)


def test_js_shap_matches_tree_explainer(tiny_model):
    shap = pytest.importorskip("shap")
    pipe, X, mj = tiny_model
    Z = pipe[:-1].transform(X[:40])
    expected = shap.TreeExplainer(pipe[-1].named_estimators_["xgb"]).shap_values(Z)
    got = run_js("console.log(JSON.stringify(input.X.map(r => M.shapValues(input.model, r))));",
                 {"model": mj, "X": _jsonable(X[:40])})
    np.testing.assert_allclose(got, expected, atol=1e-5)


H = {"SRS": 10.75, "ORTG": 123.2, "DRTG": 111.6, "TS": 0.609, "TOV": 10.8, "OREB": 24.9, "WPCT": 0.78}
A = {"SRS": 2.3, "ORTG": 117.6, "DRTG": 115.4, "TS": 0.592, "TOV": 11.2, "OREB": 22.2, "WPCT": 0.61}


def test_js_feature_vector_matches_python():
    """model.js's formulas must match config.FEATURE_FORMULAS for every feature, by name."""
    from predict import build_feature_vector
    got = run_js("console.log(JSON.stringify(M.buildFeatureVector(input.h, input.a, input.names)));",
                 {"h": H, "a": A, "names": FEATURE_COLS})
    np.testing.assert_allclose(got, build_feature_vector(H, A), atol=1e-12)
    js_names = run_js("console.log(JSON.stringify(Object.keys(M.FORMULAS)));", {})
    assert set(js_names) == set(FEATURE_COLS)


# ── Series simulation ───────────────────────────────────────────────────────

def test_series_outcomes_known_values():
    even = series_outcomes(0.5, 0.5)
    assert even["a_wins"] == pytest.approx(0.5)
    # P(sweep) = 0.5^4; P(win in 7) = C(6,3) * 0.5^7
    assert even["a"][0] == pytest.approx(0.0625) and even["a"][3] == pytest.approx(20 / 128)
    assert series_outcomes(1.0, 1.0)["a"] == [1.0, 0.0, 0.0, 0.0]
    assert series_outcomes(1.0, 0.0)["a_wins"] == 1.0   # home court decides it: A hosts 4 of 7


def test_series_outcomes_sum_to_one_and_favour_home_court():
    r = series_outcomes(0.62, 0.45)
    assert sum(r["a"]) + sum(r["b"]) == pytest.approx(1.0)
    assert r["a_wins"] == pytest.approx(sum(r["a"]))
    swapped = series_outcomes(0.55, 0.38)   # B's view of the same matchup with A's home court
    assert r["a_wins"] > 1 - swapped["a_wins"]


def test_js_series_matches_python():
    cases = [(0.62, 0.45), (0.5, 0.5), (0.9, 0.2), (0.3, 0.1)]
    got = run_js("console.log(JSON.stringify(input.map(([h, a]) => M.seriesOutcomes(h, a))));", cases)
    for (ph, pa), js in zip(cases, got):
        py = series_outcomes(ph, pa)
        assert js["aWins"] == pytest.approx(py["a_wins"], abs=1e-12)
        np.testing.assert_allclose(js["a"], py["a"], atol=1e-12)
        np.testing.assert_allclose(js["b"], py["b"], atol=1e-12)


# ── Published site data (skips until export_web.py has been run) ─────────────

@pytest.mark.artifacts
def test_site_data_matches_current_model():
    """web/data/model.json must come from the current model.pkl (re-run export_web.py)."""
    import joblib
    paths = [WEB_DATA / "model.json", export_web.MODELS / "model.pkl", export_web.PROC / "features.parquet"]
    if not all(p.exists() for p in paths):
        pytest.skip("site data or model artifacts not built")
    mj = json.loads(paths[0].read_text())
    pipe = joblib.load(paths[1])
    X = pd.read_parquet(paths[2])[FEATURE_COLS].to_numpy(dtype=float)[:200]
    np.testing.assert_allclose(reference_predict(mj, X), pipe.predict_proba(X)[:, 1], atol=1e-5)

    meta = json.loads((WEB_DATA / "meta.json").read_text())
    teams = json.loads((WEB_DATA / "teams.json").read_text())
    assert str(meta["stat_seasons"][1]) in teams["seasons"]
    assert all(len(t) >= 20 for t in teams["seasons"].values())
