"""Explain predictions with SHAP values.

XGBoost can calculate exact SHAP values itself (TreeSHAP, ``pred_contribs=True``), so the
separate ``shap`` package and its compiler dependencies are not needed.

A SHAP value says how much one input pushed this prediction up or down. The values are in
log-odds and add up exactly to the model's raw output.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import xgboost as xgb

from payguard.features import FEATURES, MAX_RATIO, TYPE_FEATURES

# Inputs shown to people. The five type columns are one fact, so their values are summed.
LABELS = {
    "amount": "Amount",
    "oldbalanceOrg": "Sender balance before",
    "newbalanceOrig": "Sender balance after",
    "oldbalanceDest": "Recipient balance before",
    "newbalanceDest": "Recipient balance after",
    "sender_balance_gap": "Sender balance mismatch",
    "recipient_balance_gap": "Recipient balance mismatch",
    "amount_to_balance": "Share of balance moved",
    "is_high_amount": "Top 10% amount",
    "hour_of_day": "Hour of day",
    "type": "Transaction type",
}


def shap_values(model: xgb.XGBClassifier, X: pd.DataFrame) -> tuple[pd.DataFrame, float]:
    """SHAP values per input (type columns combined) and the shared base value."""
    raw = model.get_booster().predict(
        xgb.DMatrix(X[FEATURES]),
        pred_contribs=True,
        iteration_range=(0, model.best_iteration + 1),
    )
    values = pd.DataFrame(raw[:, :-1], columns=FEATURES, index=X.index)
    values["type"] = values[TYPE_FEATURES].sum(axis=1)
    return values.drop(columns=TYPE_FEATURES)[list(LABELS)], float(raw[0, -1])


def describe_value(name: str, tx: pd.Series, features: pd.Series) -> str:
    """The actual value of an input, written for a person."""
    if name == "type":
        return str(tx["type"])
    value = float(features[name])
    if name == "hour_of_day":
        return f"{int(value):02d}:00"
    if name == "is_high_amount":
        return "Yes" if value else "No"
    if name == "amount_to_balance":
        if float(tx["oldbalanceOrg"]) <= 0:
            return "empty account"
        return f"over {MAX_RATIO:.0f}x" if value >= MAX_RATIO else f"{value:.0%}"
    return f"{round(value):,}"


def explain_transaction(model, tx: pd.Series, features: pd.DataFrame) -> pd.DataFrame:
    """One row per input: label, value, SHAP value. Strongest effect first."""
    values, base = shap_values(model, features)
    row = values.iloc[0]
    table = pd.DataFrame(
        {
            "feature": row.index,
            "label": [LABELS[name] for name in row.index],
            "value": [describe_value(name, tx, features.iloc[0]) for name in row.index],
            "shap": row.to_numpy(dtype="float64"),
        }
    )
    table = table.reindex(table["shap"].abs().sort_values(ascending=False).index)
    table.attrs["base"] = base
    return table.reset_index(drop=True)


def odds_multiplier(shap: float) -> str:
    """SHAP value as a plain effect on the odds of fraud, e.g. 'x3.2'."""
    return f"x{np.exp(shap):.1f}" if shap >= 0 else f"÷{np.exp(-shap):.1f}"
