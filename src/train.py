import json
from datetime import datetime, timezone

import pandas as pd
import numpy as np
import joblib
import optuna
import warnings
from sklearn.model_selection import TimeSeriesSplit, cross_val_score
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, brier_score_loss, f1_score, log_loss, roc_auc_score
from sklearn.ensemble import StackingClassifier
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier

warnings.filterwarnings("ignore")
optuna.logging.set_verbosity(optuna.logging.WARNING)

from config import FEATURE_COLS, MODELS, PROC


def load_data():
    """Raw features in chronological order. NaNs are left for the pipeline's imputer."""
    df = pd.read_parquet(PROC / "features.parquet")
    df.sort_values("GAME_DATE", inplace=True)
    X = df[FEATURE_COLS].values
    y = df["HOME_WIN"].values
    return X, y, df


def make_pipeline(model) -> Pipeline:
    """
    Wrap a model with its preprocessing. Because imputation and scaling are
    pipeline steps, every fit (each CV fold, each Optuna trial, the final fit)
    learns medians / means / stds from its own training rows only, so no
    information from validation games leaks into training.
    """
    return Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("scale", StandardScaler()),
        ("model", model),
    ])


def tune_xgb(X, y, n_trials=40):
    tscv = TimeSeriesSplit(n_splits=5)

    def objective(trial):
        params = dict(
            n_estimators=trial.suggest_int("n_estimators", 100, 600),
            max_depth=trial.suggest_int("max_depth", 3, 8),
            learning_rate=trial.suggest_float("learning_rate", 0.01, 0.2, log=True),
            subsample=trial.suggest_float("subsample", 0.6, 1.0),
            colsample_bytree=trial.suggest_float("colsample_bytree", 0.5, 1.0),
            reg_alpha=trial.suggest_float("reg_alpha", 1e-4, 10, log=True),
            eval_metric="logloss",
            random_state=42,
            n_jobs=-1,
        )
        model = make_pipeline(XGBClassifier(**params))
        scores = cross_val_score(model, X, y, cv=tscv, scoring="roc_auc")
        return scores.mean()

    study = optuna.create_study(direction="maximize")
    study.optimize(objective, n_trials=n_trials)
    print(f"Best XGB AUC: {study.best_value:.4f}")
    return study.best_params


def tune_lgbm(X, y, n_trials=40):
    tscv = TimeSeriesSplit(n_splits=5)

    def objective(trial):
        params = dict(
            n_estimators=trial.suggest_int("n_estimators", 100, 600),
            max_depth=trial.suggest_int("max_depth", 3, 8),
            learning_rate=trial.suggest_float("learning_rate", 0.01, 0.2, log=True),
            subsample=trial.suggest_float("subsample", 0.6, 1.0),
            colsample_bytree=trial.suggest_float("colsample_bytree", 0.5, 1.0),
            reg_alpha=trial.suggest_float("reg_alpha", 1e-4, 10, log=True),
            subsample_freq=1,   # LightGBM ignores subsample unless this is > 0
            random_state=42,
            n_jobs=-1,
            verbose=-1,
        )
        model = make_pipeline(LGBMClassifier(**params))
        scores = cross_val_score(model, X, y, cv=tscv, scoring="roc_auc")
        return scores.mean()

    study = optuna.create_study(direction="maximize")
    study.optimize(objective, n_trials=n_trials)
    print(f"Best LGBM AUC: {study.best_value:.4f}")
    return study.best_params


# Older params files stored Optuna's short trial names; map them to the real
# estimator argument names so they are not silently ignored.
_PARAM_ALIASES = {"lr": "learning_rate", "colsample": "colsample_bytree"}


def _normalize_params(params: dict) -> dict:
    return {_PARAM_ALIASES.get(k, k): v for k, v in params.items()}


def build_stack(xgb_params, lgbm_params):
    from sklearn.model_selection import KFold
    xgb_params = _normalize_params(xgb_params)
    lgbm_params = _normalize_params(lgbm_params)
    xgb = XGBClassifier(
        **xgb_params,
        eval_metric="logloss",
        random_state=42,
        n_jobs=-1,
    )
    lgbm = LGBMClassifier(
        **lgbm_params,
        subsample_freq=1,
        random_state=42,
        n_jobs=-1,
        verbose=-1,
    )
    meta = LogisticRegression(C=1.0, max_iter=1000, random_state=42)
    stack = StackingClassifier(
        estimators=[("xgb", xgb), ("lgbm", lgbm)],
        final_estimator=meta,
        cv=KFold(n_splits=5, shuffle=False),
        passthrough=False,
        n_jobs=1,
    )
    return make_pipeline(stack)

def calibration_bins(y, p, n_bins: int = 10) -> list[dict]:
    """Reliability table: games grouped by predicted probability, with the share actually won."""
    edges = np.linspace(0, 1, n_bins + 1)
    idx = np.clip(np.digitize(p, edges[1:-1]), 0, n_bins - 1)
    return [{"lo": round(float(edges[i]), 2), "hi": round(float(edges[i + 1]), 2),
             "n": int((idx == i).sum()),
             "mean_pred": round(float(p[idx == i].mean()), 4),
             "win_rate": round(float(y[idx == i].mean()), 4)}
            for i in range(n_bins) if (idx == i).any()]


def evaluate(model, X, y):
    """Time-series CV. Also pools every fold's out-of-sample predictions for
    calibration, accuracy and Brier score (games in the first training window
    are never predicted out of sample, so they are excluded)."""
    tscv = TimeSeriesSplit(n_splits=5)
    aucs, lls, f1s = [], [], []
    oof_y, oof_p = [], []

    for fold, (train_idx, val_idx) in enumerate(tscv.split(X), 1):
        model.fit(X[train_idx], y[train_idx])
        probs = model.predict_proba(X[val_idx])[:, 1]
        preds = (probs >= 0.5).astype(int)
        aucs.append(roc_auc_score(y[val_idx], probs))
        lls.append(log_loss(y[val_idx], probs))
        f1s.append(f1_score(y[val_idx], preds))
        oof_y.append(y[val_idx]); oof_p.append(probs)
        print(f"  Fold {fold}: AUC={aucs[-1]:.4f}  LogLoss={lls[-1]:.4f}  F1={f1s[-1]:.4f}")

    oof_y, oof_p = np.concatenate(oof_y), np.concatenate(oof_p)
    acc = accuracy_score(oof_y, oof_p >= 0.5)
    print(f"\nMean ROC-AUC : {np.mean(aucs):.4f} +/- {np.std(aucs):.4f}")
    print(f"Mean Log-loss: {np.mean(lls):.4f}")
    print(f"Mean F1      : {np.mean(f1s):.4f}")
    print(f"Accuracy     : {acc:.4f} (always picking the home team: {oof_y.mean():.4f})")
    return {
        "cv": "TimeSeriesSplit(n_splits=5)",
        "roc_auc": round(float(np.mean(aucs)), 4),
        "roc_auc_std": round(float(np.std(aucs)), 4),
        "log_loss": round(float(np.mean(lls)), 4),
        "f1": round(float(np.mean(f1s)), 4),
        "folds": [{"roc_auc": round(float(a), 4), "log_loss": round(float(l), 4),
                   "f1": round(float(f), 4)} for a, l, f in zip(aucs, lls, f1s)],
        "oof": {
            "n": int(len(oof_y)),
            "accuracy": round(float(acc), 4),
            "baseline_accuracy": round(float(oof_y.mean()), 4),
            "brier": round(float(brier_score_loss(oof_y, oof_p)), 4),
            "baseline_brier": round(float(brier_score_loss(oof_y, np.full_like(oof_p, oof_y.mean()))), 4),
            "calibration": calibration_bins(oof_y, oof_p),
        },
    }


if __name__ == "__main__":
    print("Loading data...")
    X, y, df = load_data()
    print(f"Dataset: {X.shape[0]} games, {X.shape[1]} features")
    print(f"Home win rate: {y.mean():.2%}\n")

    print("Tuning XGBoost...")
    xgb_params = tune_xgb(X, y, n_trials=40)

    print("\nTuning LightGBM...")
    lgbm_params = tune_lgbm(X, y, n_trials=40)

    print("\nBuilding stacking ensemble (impute -> scale -> stack pipeline)...")
    model = build_stack(xgb_params, lgbm_params)

    print("Evaluating...")
    metrics = evaluate(model, X, y)

    print("\nFitting final model on all data...")
    model.fit(X, y)

    print("Saving model...")
    joblib.dump(model, MODELS / "model.pkl")
    # Preprocessing now lives inside model.pkl; remove the old standalone scaler.
    (MODELS / "scaler.pkl").unlink(missing_ok=True)
    joblib.dump(xgb_params, MODELS / "xgb_params.pkl")
    joblib.dump(lgbm_params, MODELS / "lgbm_params.pkl")
    metrics.update(
        trained_at=datetime.now(timezone.utc).isoformat(timespec="seconds"),
        n_games=int(len(y)),
        n_features=int(X.shape[1]),
        last_game_date=str(pd.to_datetime(df["GAME_DATE"]).max().date()),
        home_win_rate=round(float(y.mean()), 4),
    )
    (MODELS / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    print("\nSaved data/models/model.pkl — training complete.")