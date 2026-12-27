"""Choose thresholds and measure models. Nothing here is hard-coded: every number shown
in the app comes from these functions running on your data.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score

TARGET_HOLD_PRECISION = 0.90
MIN_HOLD_ALERTS = 10


def review_threshold(y_true: np.ndarray, scores: np.ndarray) -> float:
    """The cut-off with the best F2 score.

    F2 counts recall more than precision, because a missed fraud usually costs more
    than an extra review.
    """
    precision, recall, thresholds = precision_recall_curve(y_true, scores)
    precision, recall = precision[:-1], recall[:-1]
    f2 = 5 * precision * recall / np.maximum(4 * precision + recall, 1e-12)
    return float(thresholds[int(np.argmax(f2))])


def hold_threshold(y_true: np.ndarray, scores: np.ndarray, review: float) -> float:
    """The lowest cut-off that is right at least 90% of the time.

    If no cut-off reaches 90% with enough alerts, the most precise one is used.
    """
    precision, _, thresholds = precision_recall_curve(y_true, scores)
    precision = precision[:-1]
    ordered = np.sort(scores)
    alerts = len(ordered) - np.searchsorted(ordered, thresholds, side="left")
    usable = (alerts >= MIN_HOLD_ALERTS) & (thresholds > review)
    if not usable.any():
        return float(min(review + (1 - review) / 2, 0.999))
    good = usable & (precision >= TARGET_HOLD_PRECISION)
    if good.any():
        return float(thresholds[np.flatnonzero(good)[0]])
    candidates = np.flatnonzero(usable)
    return float(thresholds[candidates[int(np.argmax(precision[candidates]))]])


def counts_at(y_true: np.ndarray, scores: np.ndarray, threshold: float) -> dict:
    """Confusion counts, precision, recall and F1 at one threshold."""
    y_true = np.asarray(y_true).astype(bool)
    flagged = np.asarray(scores) >= threshold
    tp = int((flagged & y_true).sum())
    fp = int((flagged & ~y_true).sum())
    fn = int((~flagged & y_true).sum())
    tn = int((~flagged & ~y_true).sum())
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"tp": tp, "fp": fp, "fn": fn, "tn": tn,
            "precision": precision, "recall": recall, "f1": f1}


def evaluate(y_true: np.ndarray, scores: np.ndarray, threshold: float) -> dict:
    """Threshold-free quality (PR-AUC, ROC-AUC) plus counts at the chosen threshold."""
    return {
        "pr_auc": float(average_precision_score(y_true, scores)),
        "roc_auc": float(roc_auc_score(y_true, scores)),
        "threshold": float(threshold),
        **counts_at(y_true, scores, threshold),
    }


def recall_by_pattern(frame: pd.DataFrame, flagged: np.ndarray) -> list[dict]:
    """How much of each planted fraud pattern was caught (simulated data only)."""
    if "fraudPattern" not in frame:
        return []
    table = (
        frame.assign(flagged=np.asarray(flagged))
        .query("isFraud == 1")
        .groupby("fraudPattern")["flagged"]
        .agg(["sum", "count"])
    )
    return [
        {"pattern": name, "caught": int(row["sum"]), "total": int(row["count"])}
        for name, row in table.iterrows()
    ]
