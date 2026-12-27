import json

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import average_precision_score

from payguard import charts, evaluation
from payguard.config import REVIEW_SCORE
from payguard.data import generate_transactions
from payguard.explain import explain_transaction, shap_values
from payguard.features import FEATURES, build_features
from payguard.scoring import load_bundle, red_flags, risk_score
from payguard.training import MODEL_COLUMNS, split_by_time, train_and_save


def test_labels_are_never_features():
    assert not {"isFraud", "isFlaggedFraud", "fraudPattern", "step"} & set(FEATURES)


def test_one_payment_gets_the_same_features_alone_and_in_a_batch(transactions):
    """The reference project's high-amount flag was always 0 for a single payment."""
    batch = build_features(transactions, 10_000)
    index = transactions["amount"].idxmax()
    alone = build_features(transactions.loc[[index]], 10_000)
    pd.testing.assert_frame_equal(alone, batch.loc[[index]])
    assert alone["is_high_amount"].iloc[0] == 1


def test_cash_in_adds_to_the_sender():
    row = pd.DataFrame([dict(step=1, type="CASH_IN", amount=100.0, nameOrig="C1", nameDest="C2",
                             oldbalanceOrg=50.0, newbalanceOrig=150.0,
                             oldbalanceDest=500.0, newbalanceDest=400.0)])
    features = build_features(row, 1_000).iloc[0]
    assert features["sender_balance_gap"] == 0
    assert features["recipient_balance_gap"] == 0


def test_features_are_finite_for_empty_accounts():
    row = pd.DataFrame([dict(step=1, type="TRANSFER", amount=100.0, nameOrig="C1", nameDest="C2",
                             oldbalanceOrg=0.0, newbalanceOrig=0.0,
                             oldbalanceDest=0.0, newbalanceDest=0.0)])
    assert np.isfinite(build_features(row, 1_000).to_numpy()).all()


def test_split_is_in_time_order(transactions):
    train, val, test = split_by_time(transactions)
    assert train["step"].max() < val["step"].min()
    assert val["step"].max() < test["step"].min()
    assert len(train) + len(val) + len(test) == len(transactions)


def test_model_beats_the_baselines_but_is_not_perfect(bundle):
    metrics = bundle.metadata["metrics"]
    base_rate = bundle.scored["isFraud"].mean()
    assert metrics["XGBoost"]["pr_auc"] > 10 * base_rate
    assert metrics["XGBoost"]["pr_auc"] > metrics["Isolation Forest"]["pr_auc"]
    # A perfect score would mean the label leaks into the inputs.
    assert metrics["XGBoost"]["pr_auc"] < 0.95


def test_saved_metrics_match_the_saved_predictions(bundle):
    saved = bundle.metadata["metrics"]["XGBoost"]
    y, p = bundle.scored["isFraud"], bundle.scored["p_xgboost"]
    assert average_precision_score(y, p) == pytest.approx(saved["pr_auc"])
    counts = evaluation.counts_at(y, p, saved["threshold"])
    assert (counts["tp"], counts["fp"], counts["fn"]) == (saved["tp"], saved["fp"], saved["fn"])


def test_reloaded_model_gives_the_same_scores(bundle):
    again = load_bundle().score(bundle.scored.head(500))
    np.testing.assert_allclose(again["probability"], bundle.scored["p_xgboost"].head(500),
                               rtol=1e-5)


def test_score_scale():
    limits = {"review": 0.1, "hold": 0.7}
    np.testing.assert_allclose(
        risk_score(np.array([0, 0.05, 0.1, 0.7, 1.0]), limits), [0, 25, 50, 80, 100])
    grid = risk_score(np.linspace(0, 1, 200), limits)
    assert (np.diff(grid) > 0).all()
    # Odd thresholds must still give scores from 0 to 100.
    odd = risk_score(np.array([0.0, 0.5, 1.0]), {"review": 0.9999, "hold": 0.2})
    assert (odd >= 0).all() and (odd <= 100).all()


def test_bands_match_the_threshold(bundle):
    flagged = bundle.scored["risk_score"] >= REVIEW_SCORE - 1e-9
    above = bundle.scored["p_xgboost"] >= bundle.thresholds["review"]
    assert (flagged == above).all()


def test_shap_values_add_up_to_the_model_output(bundle):
    X = bundle.features(bundle.scored.head(300))
    values, base = shap_values(bundle.model, X)
    margin = bundle.model.predict(X, output_margin=True)
    np.testing.assert_allclose(values.sum(axis=1) + base, margin, atol=1e-3)


def test_explanation_is_sorted_and_readable(bundle, top_alert):
    X = bundle.features(top_alert.to_frame().T.infer_objects())
    reasons = explain_transaction(bundle.model, top_alert, X)
    assert reasons["shap"].abs().is_monotonic_decreasing
    assert not reasons["value"].str.contains("nan").any()
    assert red_flags(top_alert, bundle.metadata["high_amount_limit"])


def test_thresholds_on_easy_and_hopeless_scores():
    y = np.array([0] * 90 + [1] * 10)
    review = evaluation.review_threshold(y, np.linspace(0, 1, 100))
    assert evaluation.counts_at(y, np.linspace(0, 1, 100), review)["recall"] == 1
    flat = np.full(100, 0.3)
    review = evaluation.review_threshold(y, flat)
    assert review < evaluation.hold_threshold(y, flat, review) < 1


def test_too_little_fraud_gives_a_clear_error(tmp_path):
    frame = generate_transactions(5_000, seed=3)
    frame["isFraud"] = 0
    with pytest.raises(ValueError, match="fraud cases"):
        train_and_save(frame, {"kind": "csv", "name": "x", "rows": 5_000}, tmp_path)
    assert not (tmp_path / "metadata.json").exists()


def test_drawn_curves_match_the_reported_areas(bundle):
    """The charts draw fewer points than the data has. The areas must not change."""
    metrics = {name: bundle.metadata["metrics"][name] for name in MODEL_COLUMNS}
    pr = charts.precision_recall(bundle.scored, MODEL_COLUMNS, metrics)
    roc = charts.roc(bundle.scored, MODEL_COLUMNS, metrics)
    for name, steps, line in zip(MODEL_COLUMNS, pr.data, roc.data):
        assert steps.line.shape == "vh"
        step_area = np.sum(np.diff(steps.x) * steps.y[1:])
        assert step_area == pytest.approx(metrics[name]["pr_auc"], abs=0.005)
        assert np.trapezoid(line.y, line.x) == pytest.approx(metrics[name]["roc_auc"], abs=0.005)


def test_metadata_is_plain_json(bundle):
    assert json.loads(json.dumps(bundle.metadata)) == bundle.metadata
