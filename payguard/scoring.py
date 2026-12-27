"""Load the trained model and turn its output into a 0-100 risk score.

How the score works: XGBoost gives a fraud probability. Two thresholds chosen on
validation data anchor the scale, and values in between are interpolated:

    probability 0        -> score 0
    review threshold     -> score 50
    hold threshold       -> score 80
    probability 1        -> score 100

So the score is easy to act on, but it is NOT a probability. The app shows both.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from xgboost import XGBClassifier

from payguard.config import (
    ARTIFACTS_DIR,
    BANDS,
    FRAUD_PRONE_TYPES,
    HOLD_SCORE,
    REVIEW_SCORE,
    WATCH_SCORE,
)
from payguard.features import FEATURES, build_features


@dataclass
class ModelBundle:
    """Everything the app needs to score and explain transactions."""

    model: XGBClassifier
    baselines: dict  # the two comparison models
    metadata: dict
    history: pd.DataFrame  # all loaded transactions, oldest first
    scored: pd.DataFrame  # test-period transactions with their risk scores

    @property
    def thresholds(self) -> dict:
        return self.metadata["thresholds"]

    @property
    def test_start(self) -> int:
        return self.metadata["splits"]["test"]["first_step"]

    def features(self, df: pd.DataFrame) -> pd.DataFrame:
        return build_features(df, self.metadata["high_amount_limit"])

    def score(self, df: pd.DataFrame) -> pd.DataFrame:
        """Return a copy of ``df`` with probability, risk_score and band columns."""
        probability = self.model.predict_proba(self.features(df))[:, 1]
        return add_risk_columns(df.copy(), probability, self.thresholds)

    def second_opinions(self, df: pd.DataFrame) -> dict[str, bool]:
        """Would each comparison model send this one transaction to review?"""
        X = self.features(df).to_numpy()
        metrics = self.metadata["metrics"]
        logistic = self.baselines["logistic"].predict_proba(X)[0, 1]
        isolation = -self.baselines["isolation"].score_samples(X)[0]
        return {
            "Logistic regression": bool(
                logistic >= metrics["Logistic regression"]["threshold"]),
            "Isolation Forest": bool(isolation >= metrics["Isolation Forest"]["threshold"]),
        }


def is_trained(folder: Path = ARTIFACTS_DIR) -> bool:
    return (Path(folder) / "metadata.json").exists()


def load_bundle(folder: Path = ARTIFACTS_DIR) -> ModelBundle:
    folder = Path(folder)
    if not is_trained(folder):
        raise FileNotFoundError("No trained model found. Run: python run_pipeline.py")
    metadata = json.loads((folder / "metadata.json").read_text(encoding="utf-8"))
    if metadata["features"] != FEATURES:
        raise ValueError(
            "The saved model was trained with different features. Run: python run_pipeline.py"
        )
    model = XGBClassifier()
    model.load_model(folder / "xgboost.json")
    return ModelBundle(
        model=model,
        baselines=joblib.load(folder / "baselines.joblib"),
        metadata=metadata,
        history=pd.read_parquet(folder / "history.parquet"),
        scored=pd.read_parquet(folder / "scored_test.parquet"),
    )


def risk_score(probability: np.ndarray, thresholds: dict) -> np.ndarray:
    review = float(np.clip(thresholds["review"], 1e-6, 0.998))
    hold = float(np.clip(thresholds["hold"], review + 1e-6, 0.999))
    return np.interp(probability, [0, review, hold, 1], [0, REVIEW_SCORE, HOLD_SCORE, 100])


def add_risk_columns(df: pd.DataFrame, probability: np.ndarray, thresholds: dict) -> pd.DataFrame:
    score = risk_score(probability, thresholds)
    edges = [-np.inf, WATCH_SCORE, REVIEW_SCORE, HOLD_SCORE, np.inf]
    df["probability"] = np.asarray(probability, dtype="float64")
    df["risk_score"] = score
    df["band"] = pd.cut(score, edges, labels=BANDS, right=False).astype(str)
    return df


def red_flags(tx: pd.Series, amount_limit: float) -> list[str]:
    """Plain rules an analyst would check by eye. They do not change the score."""
    flags = []
    amount, balance = float(tx["amount"]), float(tx["oldbalanceOrg"])
    if tx["type"] in FRAUD_PRONE_TYPES and balance > 0 and 0.85 <= amount / balance <= 1:
        flags.append(f"Moves {amount / balance:.0%} of the sender's balance in one payment.")
    if amount > balance and tx["type"] != "CASH_IN":
        flags.append("The amount is larger than the sender's recorded balance.")
    if amount > amount_limit:
        flags.append(f"Larger than 90% of past payments (limit {amount_limit:,.0f}).")
    hour = (int(tx["step"]) - 1) % 24
    if hour < 6:
        flags.append(f"Made at night ({hour:02d}:00 to {hour:02d}:59).")
    gap = float(tx["oldbalanceDest"]) + amount - float(tx["newbalanceDest"])
    if tx["type"] in FRAUD_PRONE_TYPES and abs(gap) > max(1.0, 0.01 * amount):
        flags.append("The recipient's recorded balance does not match the payment.")
    return flags
