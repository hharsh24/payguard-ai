import io

import numpy as np
import pandas as pd
import pytest

from payguard.config import FRAUD_PRONE_TYPES, REQUIRED_COLUMNS, TRANSACTION_TYPES
from payguard.data import generate_transactions, load_csv


def test_simulated_data_has_the_paysim_columns(transactions):
    assert set(REQUIRED_COLUMNS + ["isFraud", "isFlaggedFraud"]) <= set(transactions.columns)
    assert len(transactions) == 30_000
    assert set(transactions["type"]) == set(TRANSACTION_TYPES)
    assert transactions["step"].is_monotonic_increasing
    assert transactions["step"].between(1, 744).all()
    assert transactions["transaction_id"].is_unique
    assert (transactions["nameOrig"] != transactions["nameDest"]).all()


def test_fraud_rate_and_types(transactions):
    assert transactions["isFraud"].mean() == pytest.approx(0.013, abs=0.0005)
    assert set(transactions.loc[transactions["isFraud"] == 1, "type"]) <= set(FRAUD_PRONE_TYPES)


def test_same_seed_same_data():
    first, second = generate_transactions(2_000, seed=1), generate_transactions(2_000, seed=1)
    pd.testing.assert_frame_equal(first, second)
    assert not first.equals(generate_transactions(2_000, seed=2))


def test_account_balances_follow_on(transactions):
    """The balance before a payment is the true balance after the account's previous one."""
    moves = transactions[transactions["type"].isin(FRAUD_PRONE_TYPES)]
    expected = (moves["oldbalanceOrg"] - moves["amount"]).clip(lower=0)
    on_time = np.isclose(moves["newbalanceOrig"], expected, atol=0.02).mean()
    assert 0.95 < on_time < 0.99  # about 3% are recorded late, by design


def test_late_records_do_not_reveal_fraud(transactions):
    """Guards against the leak found in the reference generator."""
    moves = transactions[transactions["type"].isin(FRAUD_PRONE_TYPES)
                         & (transactions["amount"] > 100)]
    late = (moves["oldbalanceDest"] + moves["amount"] - moves["newbalanceDest"]).abs() > 1
    fraud = moves["isFraud"] == 1
    assert abs(late[fraud].mean() - late[~fraud].mean()) < 0.05


def _csv(frame):
    return io.BytesIO(frame.to_csv(index=False).encode())


def test_csv_round_trip(transactions):
    small = transactions.head(3_000)
    loaded, report = load_csv(_csv(small.drop(columns=["transaction_id"])))
    assert report.rows_read == report.rows_kept == 3_000
    assert report.notes == []
    pd.testing.assert_series_equal(loaded["amount"], small["amount"])
    assert loaded["nameOrig"].tolist() == small["nameOrig"].tolist()


def test_large_csv_is_sampled_and_says_so(transactions):
    loaded, report = load_csv(_csv(transactions), max_rows=5_000)
    assert len(loaded) == 5_000
    assert "random sample" in report.notes[0]
    assert loaded["step"].is_monotonic_increasing


def test_bad_rows_are_dropped_and_reported(transactions):
    frame = transactions.head(100).drop(columns=["transaction_id"]).astype({"amount": object})
    frame.loc[0, "amount"] = "abc"
    frame.loc[1, "amount"] = -5
    frame.loc[2, "type"] = "CRYPTO"
    frame.loc[3, "isFraud"] = 9
    loaded, report = load_csv(_csv(frame))
    assert len(loaded) == 96
    assert len(report.notes) == 4


def test_missing_columns_give_a_clear_error(transactions):
    with pytest.raises(ValueError, match="oldbalanceOrg"):
        load_csv(_csv(transactions.head(10).drop(columns=["oldbalanceOrg"])))
    with pytest.raises(ValueError, match="isFraud"):
        load_csv(_csv(transactions.head(10).drop(columns=["isFraud"])))


def test_label_is_optional_for_scoring(transactions):
    loaded, _ = load_csv(_csv(transactions.head(10).drop(columns=["isFraud"])), need_label=False)
    assert len(loaded) == 10


def test_empty_file():
    with pytest.raises(ValueError):
        load_csv(io.BytesIO(b""))
