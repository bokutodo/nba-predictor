import numpy as np
import pytest
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import TimeSeriesSplit
from sklearn.pipeline import Pipeline

import train
from train import _normalize_params, build_stack, evaluate, make_pipeline

SMALL = dict(n_estimators=20, max_depth=3, learning_rate=0.1,
             subsample=0.9, colsample_bytree=0.9, reg_alpha=0.01)


@pytest.fixture
def data():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(240, 19))
    y = (X[:, 0] + 0.5 * rng.normal(size=240) > 0).astype(int)
    return X, y


def test_make_pipeline_steps():
    p = make_pipeline(LogisticRegression())
    assert [n for n, _ in p.steps] == ["impute", "scale", "model"]


def test_preprocessing_is_fitted_on_training_rows_only():
    """Leakage guard: after fitting on the first fold, the scaler and imputer
    must reflect only those rows, not the (very different) later rows."""
    rng = np.random.default_rng(1)
    X = np.vstack([rng.normal(0, 1, (60, 19)),        # early games
                   rng.normal(1000, 1, (60, 19))])    # later games, wildly different
    X[0, 3] = np.nan
    y = rng.integers(0, 2, len(X))

    # First fold of the same splitter train.py uses: train = early rows only
    train_idx, val_idx = next(TimeSeriesSplit(n_splits=2).split(X))
    assert train_idx.max() < 60 <= val_idx.max()
    X_tr = X[train_idx]

    p = make_pipeline(LogisticRegression()).fit(X_tr, y[train_idx])

    medians = np.nanmedian(X_tr, axis=0)
    imputed = np.where(np.isnan(X_tr), medians, X_tr)
    assert p.named_steps["impute"].statistics_ == pytest.approx(medians)
    assert p.named_steps["scale"].mean_ == pytest.approx(imputed.mean(axis=0))
    assert np.abs(p.named_steps["scale"].mean_).max() < 1   # no trace of the ~1000 rows


def test_pipeline_imputes_missing_values(data):
    X, y = data
    X = X.copy()
    X[::7, 2] = np.nan
    p = make_pipeline(LogisticRegression()).fit(X, y)
    assert np.isfinite(p.predict_proba(X)).all()


def test_normalize_params_maps_legacy_keys():
    assert _normalize_params({"lr": 0.1, "colsample": 0.5, "max_depth": 3}) == \
        {"learning_rate": 0.1, "colsample_bytree": 0.5, "max_depth": 3}


def test_build_stack_applies_tuned_params():
    model = build_stack(SMALL, {**SMALL, "lr": 0.05})
    assert isinstance(model, Pipeline)
    stack = model.named_steps["model"]
    xgb, lgbm = dict(stack.estimators)["xgb"], dict(stack.estimators)["lgbm"]
    assert xgb.get_params()["learning_rate"] == pytest.approx(0.1)
    assert lgbm.get_params()["learning_rate"] == pytest.approx(0.05)  # legacy key honoured
    assert lgbm.get_params()["subsample_freq"] == 1                    # bagging enabled


def test_stack_fits_and_predicts_raw_input(data):
    X, y = data
    model = build_stack(SMALL, SMALL).fit(X, y)
    probs = model.predict_proba(X)[:, 1]
    assert probs.shape == (len(X),)
    assert ((probs > 0) & (probs < 1)).all()


def test_evaluate_returns_mean_auc_on_learnable_signal(data, capsys):
    X, y = data
    metrics = evaluate(build_stack(SMALL, SMALL), X, y)
    assert 0.7 < metrics["roc_auc"] <= 1.0
    assert len(metrics["folds"]) == 5
    assert {"roc_auc_std", "log_loss", "f1"} <= set(metrics)
    assert "Mean ROC-AUC" in capsys.readouterr().out

    oof = metrics["oof"]
    # every game after the first training window is predicted exactly once
    assert oof["n"] == 5 * (len(y) // 6)
    assert sum(b["n"] for b in oof["calibration"]) == oof["n"]
    assert 0 <= oof["brier"] <= 1 and 0 <= oof["accuracy"] <= 1
    assert oof["accuracy"] > oof["baseline_accuracy"]   # learnable signal beats the majority class


def test_calibration_bins_group_by_predicted_probability():
    y = np.array([0, 1, 1, 1, 0, 1])
    p = np.array([0.05, 0.15, 0.55, 0.58, 0.95, 0.99])
    bins = train.calibration_bins(y, p, n_bins=10)
    assert [(b["lo"], b["n"]) for b in bins] == [(0.0, 1), (0.1, 1), (0.5, 2), (0.9, 2)]
    assert bins[2]["win_rate"] == 1.0 and bins[2]["mean_pred"] == pytest.approx(0.565)
    assert bins[3]["win_rate"] == 0.5


def test_tuning_returns_valid_param_names(data):
    X, y = data
    params = train.tune_xgb(X, y, n_trials=2)
    assert {"learning_rate", "colsample_bytree"} <= set(params)
    assert not {"lr", "colsample"} & set(params)
