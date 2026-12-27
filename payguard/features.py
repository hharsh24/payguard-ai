"""Turn raw transactions into the numbers the models read.

The balance checks, the amount-to-balance ratio, the high-amount flag and the hour of
day come from aldeeian/fraud-detection-ml. Changes made here:

* CASH_IN adds money to the sender, so its balance check uses the opposite sign.
* "High amount" is a fixed limit learned from the training data. The original
  recalculated it for each batch, so it was always 0 when scoring one transaction.
* ``step`` is not a feature. The test period lies in the future, so the model must not
  learn from the calendar position.
* Transaction type is one column per type instead of an arbitrary number.
* ``isFlaggedFraud`` and ``fraudPattern`` are never features.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from payguard.config import TRANSACTION_TYPES

TYPE_FEATURES = [f"type_{t}" for t in TRANSACTION_TYPES]
FEATURES = [
    "amount",
    "oldbalanceOrg",
    "newbalanceOrig",
    "oldbalanceDest",
    "newbalanceDest",
    "sender_balance_gap",
    "recipient_balance_gap",
    "amount_to_balance",
    "is_high_amount",
    "hour_of_day",
    *TYPE_FEATURES,
]

MAX_RATIO = 10.0


def high_amount_limit(train: pd.DataFrame) -> float:
    """The amount that only the top 10% of training transactions exceed."""
    return float(train["amount"].quantile(0.90))


def build_features(df: pd.DataFrame, amount_limit: float) -> pd.DataFrame:
    """Return one row of model inputs per transaction, in the fixed FEATURES order."""
    amount = df["amount"].astype("float64")
    old_sender = df["oldbalanceOrg"].astype("float64")
    old_recipient = df["oldbalanceDest"].astype("float64")
    # CASH_IN moves money into the sender's account; other types move it out.
    direction = np.where(df["type"] == "CASH_IN", 1.0, -1.0)
    is_merchant = df["nameDest"].astype(str).str.startswith("M")

    out = pd.DataFrame(index=df.index)
    out["amount"] = amount
    out["oldbalanceOrg"] = old_sender
    out["newbalanceOrig"] = df["newbalanceOrig"].astype("float64")
    out["oldbalanceDest"] = old_recipient
    out["newbalanceDest"] = df["newbalanceDest"].astype("float64")
    # Gap between the balance we expect after the payment and the one on record.
    out["sender_balance_gap"] = old_sender + direction * amount - out["newbalanceOrig"]
    gap = old_recipient - direction * amount - out["newbalanceDest"]
    out["recipient_balance_gap"] = gap.where(~is_merchant, 0.0)  # merchants have no balance
    # An empty account that still sends money gets the maximum ratio.
    ratio = amount / old_sender.where(old_sender > 0)
    out["amount_to_balance"] = ratio.fillna(MAX_RATIO).clip(0, MAX_RATIO)
    out["is_high_amount"] = (amount > amount_limit).astype("float64")
    out["hour_of_day"] = (df["step"] - 1) % 24
    for transaction_type, column in zip(TRANSACTION_TYPES, TYPE_FEATURES):
        out[column] = (df["type"] == transaction_type).astype("float64")
    return out[FEATURES].astype("float32")
