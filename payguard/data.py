"""Get transactions: simulate them, or load a PaySim-format CSV.

The idea of a built-in PaySim-style generator, its ~1.3% fraud rate and its
"75% typical / 25% stealthy" fraud mix come from aldeeian/fraud-detection-ml.
The generator below is a rewrite with three changes:

* Every account has a running balance, so an account's history is consistent.
  (The original drew a new random balance for every transaction.)
* Recorded balances follow the same rules for fraud and for normal payments, so
  no arithmetic trick gives the label away.
* Stolen money moves through small groups of "mule" accounts, which gives the
  graph analysis something to find. The groups are planted by this code.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from payguard.config import (
    FRAUD_PRONE_TYPES,
    LABEL_COLUMN,
    NUMERIC_COLUMNS,
    RANDOM_SEED,
    REQUIRED_COLUMNS,
    TRANSACTION_TYPES,
)

HOURS = 744  # PaySim simulates about 31 days, one step per hour.

# Share of each transaction type in the public PaySim dataset (rounded).
TYPE_SHARES = {
    "PAYMENT": 0.338,
    "TRANSFER": 0.084,
    "CASH_OUT": 0.352,
    "DEBIT": 0.006,
    "CASH_IN": 0.220,
}
# Median amount and spread (log scale) of normal payments. Chosen for this demo.
AMOUNT_SHAPE = {
    "PAYMENT": (900, 1.0),
    "TRANSFER": (9_000, 1.4),
    "CASH_OUT": (4_000, 1.3),
    "DEBIT": (1_500, 0.9),
    "CASH_IN": (6_000, 1.2),
}


# ---------------------------------------------------------------------------
# Simulation
# ---------------------------------------------------------------------------


def _hour_weights(kind: str) -> np.ndarray:
    """Relative activity for each hour of the day."""
    weights = np.ones(24)
    if kind == "normal":
        weights[0:6] = 0.25
        weights[9:21] = 2.0
    else:  # fraud leans towards the night, but happens at every hour
        weights[0:6] = 2.5
    return weights


def _sample_times(rng: np.random.Generator, size: int, kind: str) -> np.ndarray:
    """Random times in hours, following the daily activity pattern."""
    weights = np.tile(_hour_weights(kind), HOURS // 24)
    hours = rng.choice(HOURS, size=size, p=weights / weights.sum())
    return hours + rng.random(size)


def _plan_fraud_chains(rng, n_events: int, mule_groups: list[np.ndarray]) -> list[tuple]:
    """Plan account takeovers: victim -> mule (-> second mule) -> cash out.

    Returns (time, type, sender, recipient, pattern). A sender of -1 means "pick a
    victim when the event happens". Amounts are also decided at that moment,
    because they depend on the balance the account has by then.
    """
    # Each group works in one burst of about three days.
    starts = rng.uniform(0, HOURS - 80, size=len(mule_groups))
    night_weights = _hour_weights("fraud")
    night_weights = night_weights / night_weights.sum()
    events: list[tuple] = []
    while len(events) < n_events:
        group = int(rng.integers(len(mule_groups)))
        members = mule_groups[group]
        mules, agent = members[:-1], int(members[-1])
        day = int(rng.integers(0, 3))
        first_midnight = np.ceil(starts[group] / 24) * 24
        time = first_midnight + 24 * day + rng.choice(24, p=night_weights) + rng.random()

        mule = int(rng.choice(mules))
        chain = [(time, "TRANSFER", -1, mule, "takeover")]
        if rng.random() < 0.35:
            second = int(rng.choice(mules[mules != mule]))
            time += rng.uniform(0.3, 4)
            chain.append((time, "TRANSFER", mule, second, "layering"))
            mule = second
        time += rng.uniform(0.3, 6)
        chain.append((time, "CASH_OUT", mule, agent, "cash_out"))
        events.extend(event for event in chain if event[0] < HOURS)
    return events[:n_events]


def generate_transactions(
    n_rows: int = 100_000, seed: int = RANDOM_SEED, fraud_rate: float = 0.013
) -> pd.DataFrame:
    """Simulate PaySim-style transactions in time order.

    The extra column ``fraudPattern`` records how each fraud was planted. It is only
    used to explain test results and is never given to the model.
    """
    if n_rows < 1_000:
        raise ValueError("Generate at least 1,000 rows.")
    rng = np.random.default_rng(seed)

    n_fraud = max(int(n_rows * fraud_rate), 30)
    n_stealth = n_fraud // 4
    n_chain = n_fraud - n_stealth
    n_normal = n_rows - n_chain

    # Accounts. Customers start with C and merchants with M, as in PaySim.
    n_customers = max(n_rows // 6, 400)
    n_merchants = max(n_rows // 100, 50)
    ids = rng.choice(900_000_000, size=n_customers + n_merchants, replace=False) + 100_000_000
    names = np.array(
        [f"C{i}" for i in ids[:n_customers]] + [f"M{i}" for i in ids[n_customers:]], dtype=object
    )
    balance = rng.lognormal(np.log(15_000), 1.4, size=n_customers).round(2).tolist()

    # Mule groups: two to four mules plus one cash-out agent.
    n_groups = max(n_chain // 24, 2)
    sizes = rng.integers(3, 6, size=n_groups)
    pool = rng.choice(n_customers, size=int(sizes.sum()), replace=False)
    mule_groups = np.split(pool, np.cumsum(sizes)[:-1])
    is_mule = np.zeros(n_customers, dtype=bool)
    is_mule[pool] = True

    # Normal activity. Some customers are much more active than others.
    activity = rng.gamma(1.5, size=n_customers)
    activity /= activity.sum()
    types = rng.choice(
        list(TYPE_SHARES), size=n_normal, p=np.array(list(TYPE_SHARES.values()))
    )
    senders = rng.choice(n_customers, size=n_normal, p=activity)
    recipients = rng.integers(0, n_customers, size=n_normal)
    recipients = np.where(recipients == senders, (recipients + 1) % n_customers, recipients)
    to_merchant = np.isin(types, ["PAYMENT", "DEBIT"])
    recipients[to_merchant] = n_customers + rng.integers(0, n_merchants, size=to_merchant.sum())
    medians = np.array([AMOUNT_SHAPE[t][0] for t in types], dtype=float)
    spreads = np.array([AMOUNT_SHAPE[t][1] for t in types])
    amounts = medians * np.exp(rng.normal(size=n_normal) * spreads)
    times = _sample_times(rng, n_normal, "normal")

    # Stealthy fraud: ordinary-looking payments that happen to be theft. Most of the
    # stolen transfers still end up with a mule.
    pattern = np.full(n_normal, "none", dtype=object)
    eligible = np.flatnonzero(np.isin(types, FRAUD_PRONE_TYPES) & ~is_mule[senders])
    stealth = rng.choice(eligible, size=min(n_stealth, len(eligible)), replace=False)
    pattern[stealth] = "stealth"
    to_mule = stealth[rng.random(len(stealth)) < 0.6]
    recipients[to_mule] = rng.choice(pool, size=len(to_mule))

    events = list(
        zip(times.tolist(), types.tolist(), senders.tolist(), recipients.tolist(),
            pattern.tolist(), amounts.tolist())
    )
    events += [(*event, None) for event in _plan_fraud_chains(rng, n_chain, mule_groups)]
    events.sort(key=lambda event: event[0])

    # Random draws used while replaying the events, made up front for speed.
    n = len(events)
    u = rng.random((n, 4)).tolist()
    victims = rng.choice(np.flatnonzero(~is_mule), size=(n, 5)).tolist()

    rows = []
    for (time, kind, sender, recipient, how, amount), (u1, u2, u3, u4), candidates in zip(
        events, u, victims
    ):
        if sender == -1:  # fraudsters go for the richest account they can reach
            sender = max(candidates, key=balance.__getitem__)
        old_sender = balance[sender]

        if how == "takeover":
            share = 0.85 + 0.15 * u1 if u2 < 0.8 else 0.3 + 0.5 * u1
            amount = old_sender * share
        elif how in ("layering", "cash_out"):
            amount = old_sender * (0.88 + 0.12 * u1)
        elif kind in FRAUD_PRONE_TYPES and u1 < 0.10:
            amount = old_sender * (0.85 + 0.15 * u2)  # people do empty their own accounts
        elif kind != "CASH_IN" and amount > old_sender and u1 < 0.90:
            amount = old_sender * (0.1 + 0.7 * u2)  # most people stay within their balance
        amount = max(round(amount, 2), 1.0)

        # CASH_IN pays into the sender's account; every other type pays out of it.
        # As in PaySim, a payment larger than the balance leaves a balance of 0.
        direction = 1 if kind == "CASH_IN" else -1
        new_sender = round(max(old_sender + direction * amount, 0.0), 2)
        balance[sender] = new_sender

        if recipient >= n_customers:  # PaySim does not record merchant balances
            old_recipient = new_recipient = 0.0
        else:
            old_recipient = balance[recipient]
            new_recipient = round(max(old_recipient - direction * amount, 0.0), 2)
            balance[recipient] = new_recipient

        # Late bookkeeping: some records show the old balance as the new one.
        # Equally likely for fraud and for normal payments.
        shown_sender = old_sender if u3 < 0.03 else new_sender
        shown_recipient = old_recipient if u4 < 0.06 else new_recipient
        rows.append((int(time) + 1, kind, amount, sender, old_sender, shown_sender,
                     recipient, old_recipient, shown_recipient, how))

    df = pd.DataFrame(
        rows,
        columns=["step", "type", "amount", "nameOrig", "oldbalanceOrg", "newbalanceOrig",
                 "nameDest", "oldbalanceDest", "newbalanceDest", "fraudPattern"],
    )
    df["nameOrig"] = names[df["nameOrig"].to_numpy()]
    df["nameDest"] = names[df["nameDest"].to_numpy()]
    df[LABEL_COLUMN] = (df["fraudPattern"] != "none").astype("int8")
    # PaySim's own simple rule: flag any transfer above 200,000.
    df["isFlaggedFraud"] = ((df["type"] == "TRANSFER") & (df["amount"] > 200_000)).astype("int8")
    return _add_ids(df)


# ---------------------------------------------------------------------------
# Loading and checking files
# ---------------------------------------------------------------------------


@dataclass
class LoadReport:
    """What happened while a file was read, so nothing is dropped silently."""

    rows_read: int = 0
    rows_kept: int = 0
    notes: list[str] = field(default_factory=list)


def load_csv(
    source, max_rows: int = 500_000, need_label: bool = True, seed: int = RANDOM_SEED
) -> tuple[pd.DataFrame, LoadReport]:
    """Read a PaySim-format CSV from a path or an uploaded file.

    The full PaySim file has 6.3 million rows, too many for a small laptop. The file is
    read in pieces and, if it is larger than ``max_rows``, a uniform random sample is
    kept. The natural fraud rate is preserved.
    """
    header = pd.read_csv(source, nrows=0)
    if hasattr(source, "seek"):
        source.seek(0)
    wanted = REQUIRED_COLUMNS + ([LABEL_COLUMN] if need_label else [])
    missing = [c for c in wanted if c not in header.columns]
    if missing:
        raise ValueError(
            "This file is not in PaySim format. Missing columns: " + ", ".join(missing)
        )
    optional = [LABEL_COLUMN, "isFlaggedFraud", "fraudPattern"]
    use = REQUIRED_COLUMNS + [c for c in optional if c in header.columns]

    rng = np.random.default_rng(seed)
    report = LoadReport()
    kept = pd.DataFrame()
    for chunk in pd.read_csv(source, usecols=use, chunksize=250_000, low_memory=False):
        report.rows_read += len(chunk)
        chunk["_order"] = chunk.index
        chunk["_key"] = rng.random(len(chunk))
        kept = chunk if kept.empty else pd.concat([kept, chunk], ignore_index=True)
        if len(kept) > max_rows:
            kept = kept.nsmallest(max_rows, "_key")
    if kept.empty:
        raise ValueError("The file has no rows.")
    if report.rows_read > max_rows:
        report.notes.append(
            f"Kept a random sample of {max_rows:,} of {report.rows_read:,} rows to save memory."
        )
    kept = kept.sort_values("_order").drop(columns=["_order", "_key"])
    df = clean(kept, report, need_label=need_label)
    report.rows_kept = len(df)
    return df, report


def clean(df: pd.DataFrame, report: LoadReport, need_label: bool = True) -> pd.DataFrame:
    """Drop rows that cannot be used and note how many were dropped and why."""
    df = df.copy()

    def drop(bad: pd.Series, reason: str) -> None:
        nonlocal df
        if bad.any():
            report.notes.append(f"Dropped {int(bad.sum()):,} rows: {reason}.")
            df = df[~bad]

    for column in NUMERIC_COLUMNS:
        df[column] = pd.to_numeric(df[column], errors="coerce").astype("float64")
    drop(~np.isfinite(df[NUMERIC_COLUMNS]).all(axis=1), "missing or non-numeric values")
    drop((df[NUMERIC_COLUMNS] < 0).any(axis=1), "negative amounts, balances or steps")
    df["type"] = df["type"].astype(str).str.strip().str.upper()
    drop(~df["type"].isin(TRANSACTION_TYPES), "unknown transaction type")
    if need_label:
        df[LABEL_COLUMN] = pd.to_numeric(df[LABEL_COLUMN], errors="coerce")
        drop(~df[LABEL_COLUMN].isin([0, 1]), "fraud label is not 0 or 1")
        df[LABEL_COLUMN] = df[LABEL_COLUMN].astype("int8")
    drop(df.duplicated(), "exact duplicates")
    if df.empty:
        raise ValueError("No usable rows are left after cleaning. " + " ".join(report.notes))

    df["step"] = df["step"].astype("int64")
    df["nameOrig"] = df["nameOrig"].astype(str)
    df["nameDest"] = df["nameDest"].astype(str)
    return _add_ids(df.sort_values("step", kind="stable"))


def _add_ids(df: pd.DataFrame) -> pd.DataFrame:
    df = df.reset_index(drop=True)
    df.insert(0, "transaction_id", [f"TX-{i:07d}" for i in range(1, len(df) + 1)])
    return df
