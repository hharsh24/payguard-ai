"""Train three models, pick thresholds, test them, and save everything the app needs.

* Isolation Forest: learns only what normal looks like (from aldeeian/fraud-detection-ml).
* Logistic regression: a simple supervised baseline (from Farhankhan-99/financial-fraud-detection).
* XGBoost: the main model in both reference projects, and the one used for risk scores.

The data is split by time, not at random. The models train on the past and are tested on
the newest 20%, which is closer to how a fraud model is really used. The test period is
used once, at the end; thresholds and early stopping use the validation period.
"""

from __future__ import annotations

import json
import os
import platform
import warnings
from datetime import datetime
from importlib.metadata import version
from pathlib import Path
from typing import Callable

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler
from xgboost import XGBClassifier

from payguard import evaluation
from payguard.config import (
    ARTIFACTS_DIR,
    LABEL_COLUMN,
    RANDOM_SEED,
    TRAIN_FRACTION,
    VALIDATION_FRACTION,
)
from payguard.explain import shap_values
from payguard.features import FEATURES, build_features, high_amount_limit
from payguard.scoring import add_risk_columns

# A few threads are enough for this data and leave the laptop usable.
THREADS = max(1, min(4, (os.cpu_count() or 2) - 1))
MIN_FRAUD_PER_SPLIT = 10

MODEL_COLUMNS = {
    "XGBoost": "p_xgboost",
    "Logistic regression": "p_logistic",
    "Isolation Forest": "s_isolation",
}


def signed_log(x):
    """Shrink very large amounts while keeping the sign. Used before scaling."""
    return np.sign(x) * np.log1p(np.abs(x))


def split_by_time(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Oldest rows train, middle rows validate, newest rows test. Hours are never split."""
    steps = df["step"].to_numpy()
    first = steps[int(len(df) * TRAIN_FRACTION)]
    second = steps[int(len(df) * (TRAIN_FRACTION + VALIDATION_FRACTION))]
    parts = df[steps < first], df[(steps >= first) & (steps < second)], df[steps >= second]
    for name, part in zip(("training", "validation", "test"), parts):
        frauds = int(part[LABEL_COLUMN].sum()) if len(part) else 0
        if frauds < MIN_FRAUD_PER_SPLIT or frauds == len(part):
            raise ValueError(
                f"The {name} period has {frauds} fraud cases in {len(part):,} rows. At least "
                f"{MIN_FRAUD_PER_SPLIT} are needed, along with normal rows. Use more data."
            )
    return parts


def fit_isolation_forest(X: pd.DataFrame, y: np.ndarray, seed: int) -> IsolationForest:
    """Learn what normal transactions look like. Fraud rows are left out on purpose."""
    normal = X[y == 0]
    return IsolationForest(
        n_estimators=150, max_samples=min(2_048, len(normal)), random_state=seed, n_jobs=THREADS
    ).fit(normal.to_numpy())


def fit_logistic(X: pd.DataFrame, y: np.ndarray, seed: int):
    model = make_pipeline(
        FunctionTransformer(signed_log),
        StandardScaler(),
        LogisticRegression(class_weight="balanced", max_iter=2_000, random_state=seed),
    )
    return model.fit(X.to_numpy(), y)


def fit_xgboost(X, y, X_val, y_val, seed: int) -> XGBClassifier:
    """No oversampling and no class weights: both distort the predicted probability.

    The rare fraud class is handled by choosing the alert threshold on validation data.
    """
    model = XGBClassifier(
        n_estimators=800,
        learning_rate=0.05,
        max_depth=5,
        min_child_weight=3,
        subsample=0.8,
        colsample_bytree=0.8,
        tree_method="hist",
        eval_metric="aucpr",
        early_stopping_rounds=50,
        random_state=seed,
        n_jobs=THREADS,
    )
    return model.fit(X, y, eval_set=[(X_val, y_val)], verbose=False)


def train_and_save(
    df: pd.DataFrame,
    source: dict,
    artifacts_dir: Path = ARTIFACTS_DIR,
    seed: int = RANDOM_SEED,
    progress: Callable[[float, str], None] = lambda fraction, text: None,
) -> dict:
    """Run the whole pipeline and return the metadata that was saved."""
    progress(0.05, "Splitting by time")
    train, val, test = split_by_time(df)
    limit = high_amount_limit(train)
    X_train, X_val, X_test = (build_features(part, limit) for part in (train, val, test))
    y_train, y_val, y_test = (part[LABEL_COLUMN].to_numpy() for part in (train, val, test))

    progress(0.15, "Training Isolation Forest")
    isolation = fit_isolation_forest(X_train, y_train, seed)
    progress(0.30, "Training logistic regression")
    logistic = fit_logistic(X_train, y_train, seed)
    progress(0.45, "Training XGBoost")
    booster = fit_xgboost(X_train, y_train, X_val, y_val, seed)

    progress(0.70, "Choosing thresholds and testing")
    predict = {
        "XGBoost": lambda X: booster.predict_proba(X)[:, 1],
        "Logistic regression": lambda X: logistic.predict_proba(X.to_numpy())[:, 1],
        "Isolation Forest": lambda X: -isolation.score_samples(X.to_numpy()),
    }
    metrics, scored = {}, test.copy()
    for name, score in predict.items():
        val_scores = score(X_val)
        threshold = evaluation.review_threshold(y_val, val_scores)
        test_scores = score(X_test)
        scored[MODEL_COLUMNS[name]] = test_scores
        metrics[name] = evaluation.evaluate(y_test, test_scores, threshold)
        if name == "XGBoost":
            hold = evaluation.hold_threshold(y_val, val_scores, threshold)
            thresholds = {"review": threshold, "hold": hold}
            validation = {
                "review": evaluation.counts_at(y_val, val_scores, threshold),
                "hold": evaluation.counts_at(y_val, val_scores, hold),
            }
    scored = add_risk_columns(scored, scored["p_xgboost"].to_numpy(), thresholds)

    progress(0.85, "Explaining the model")
    contributions, _ = shap_values(booster, X_test)
    importance = contributions.abs().mean().sort_values(ascending=False)

    metadata = {
        "created": datetime.now().isoformat(timespec="seconds"),
        "source": source,
        "seed": seed,
        "features": FEATURES,
        "high_amount_limit": limit,
        "thresholds": thresholds,
        "best_iteration": int(booster.best_iteration),
        "splits": {
            name: {
                "rows": len(part),
                "frauds": int(part[LABEL_COLUMN].sum()),
                "first_step": int(part["step"].min()),
                "last_step": int(part["step"].max()),
            }
            for name, part in (("train", train), ("validation", val), ("test", test))
        },
        "metrics": metrics,
        "validation": validation,
        "hold_test": evaluation.counts_at(y_test, scored["p_xgboost"], thresholds["hold"]),
        "simple_rule_test": evaluation.counts_at(
            y_test,
            ((test["type"] == "TRANSFER") & (test["amount"] > 200_000)).to_numpy(dtype=float),
            0.5,
        ),
        "recall_by_pattern": evaluation.recall_by_pattern(
            test, scored["p_xgboost"] >= thresholds["review"]
        ),
        "importance": {name: float(value) for name, value in importance.items()},
        "versions": {
            "python": platform.python_version(),
            **{p: version(p) for p in ("numpy", "pandas", "scikit-learn", "xgboost-cpu")
               if _installed(p)},
        },
    }

    progress(0.95, "Saving")
    save(artifacts_dir, booster, {"isolation": isolation, "logistic": logistic},
         df, scored, metadata)
    progress(1.0, "Done")
    return metadata


def _installed(package: str) -> bool:
    try:
        version(package)
        return True
    except Exception:  # for example the regular xgboost package is installed instead
        return False


def save(folder: Path, booster, baselines: dict, history, scored, metadata: dict) -> None:
    """Write all files. metadata.json goes last, so a half-finished save is never loaded."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    marker = folder / "metadata.json"
    marker.unlink(missing_ok=True)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        booster.save_model(folder / "xgboost.json")
    joblib.dump(baselines, folder / "baselines.joblib", compress=3)
    history.to_parquet(folder / "history.parquet", index=False)
    scored.to_parquet(folder / "scored_test.parquet", index=False)
    marker.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
