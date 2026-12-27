"""The investigation assistant.

This is NOT a language model. It matches keywords in the question, looks up the facts of
the open case and fills in a written answer. That makes it free, offline and repeatable,
and it cannot make up a number: every figure comes from the data or the trained model.
The idea of a chat assistant that knows the open transaction comes from
Farhankhan-99/financial-fraud-detection, which uses a hosted language model.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

import numpy as np
import pandas as pd

from payguard.config import (
    BAND_ACTIONS,
    FRAUD_PRONE_TYPES,
    HOLD_SCORE,
    LABEL_COLUMN,
    REVIEW_SCORE,
    SYNTHETIC_DATA_NOTICE,
)
from payguard.explain import explain_transaction, odds_multiplier
from payguard.scoring import ModelBundle, red_flags

SUGGESTED_QUESTIONS = [
    "Why did it get this score?",
    "What do we know about the sender?",
    "What do we know about the recipient?",
    "How did similar payments turn out?",
    "What should I do next?",
]


def money(value: float) -> str:
    return f"{value:,.2f}" if abs(value) < 100 else f"{value:,.0f}"


def when(step: int) -> str:
    return f"day {(int(step) - 1) // 24 + 1}, {(int(step) - 1) % 24:02d}:00"


@dataclass
class Case:
    """All the facts about one transaction, collected once and reused."""

    tx: pd.Series
    reasons: pd.DataFrame
    flags: list[str]
    sender: dict
    recipient: dict
    similar: dict


def build_case(bundle: ModelBundle, tx: pd.Series) -> Case:
    features = bundle.features(tx.to_frame().T.infer_objects())
    return Case(
        tx=tx,
        reasons=explain_transaction(bundle.model, tx, features),
        flags=red_flags(tx, bundle.metadata["high_amount_limit"]),
        sender=sender_facts(bundle.history, tx),
        recipient=recipient_facts(bundle.history, tx),
        similar=similar_payments(bundle, tx),
    )


def sender_facts(history: pd.DataFrame, tx: pd.Series) -> dict:
    """The sender's payments before this one, and money received in the day before it."""
    past = history[(history["nameOrig"] == tx["nameOrig"]) & (history["step"] <= tx["step"])]
    past = past[(past["transaction_id"] != tx["transaction_id"]) & (past["type"] != "CASH_IN")]
    received = history[
        (history["nameDest"] == tx["nameOrig"])
        & history["type"].isin(FRAUD_PRONE_TYPES)
        & history["step"].between(tx["step"] - 24, tx["step"])
    ]
    return {
        "received_1d": float(received["amount"].sum()),
        "received_from": int(received["nameOrig"].nunique()),
        "payments": len(past),
        "median": float(past["amount"].median()) if len(past) else 0.0,
        "largest": float(past["amount"].max()) if len(past) else 0.0,
        "paid_before": bool((past["nameDest"] == tx["nameDest"]).any()),
    }


def recipient_facts(history: pd.DataFrame, tx: pd.Series) -> dict:
    """Money into the recipient in the 3 days up to this payment, and out in the next day."""
    account, step = tx["nameDest"], tx["step"]
    moves = history[history["type"].isin(FRAUD_PRONE_TYPES)]
    into = moves[(moves["nameDest"] == account) & moves["step"].between(step - 71, step)]
    out = moves[(moves["nameOrig"] == account) & moves["step"].between(step, step + 24)]
    return {
        "senders_3d": int(into["nameOrig"].nunique()),
        "value_in_3d": float(into["amount"].sum()),
        "value_out_1d": float(out["amount"].sum()),
        "merchant": str(account).startswith("M"),
    }


def similar_payments(bundle: ModelBundle, tx: pd.Series, count: int = 50) -> dict:
    """The closest earlier payments by type, amount and share of balance moved.

    Only payments from before the test period are used, where the outcome is known.
    """
    history = bundle.history
    past = history[(history["step"] < bundle.test_start) & (history["type"] == tx["type"])]
    if past.empty:
        return {"count": 0, "frauds": 0, "base_rate": 0.0}

    def position(amount, balance):
        share = np.minimum(amount / np.maximum(balance, 1.0), 2.0)
        return np.log10(np.maximum(amount, 1.0)), share

    size, share = position(past["amount"].to_numpy(), past["oldbalanceOrg"].to_numpy())
    tx_size, tx_share = position(float(tx["amount"]), float(tx["oldbalanceOrg"]))
    distance = (size - tx_size) ** 2 + (2 * (share - tx_share)) ** 2
    nearest = past.iloc[np.argsort(distance, kind="stable")[:count]]
    return {
        "count": len(nearest),
        "frauds": int(nearest[LABEL_COLUMN].sum()),
        "base_rate": float(past[LABEL_COLUMN].mean()),
    }


def looks_like_pass_through(case: Case) -> bool:
    """True if the sender had just received most of this money from someone else."""
    return (
        case.tx["type"] in FRAUD_PRONE_TYPES
        and case.sender["received_1d"] >= 0.8 * float(case.tx["amount"])
        and float(case.tx["amount"]) >= 1_000
    )


class Assistant:
    """Answers questions about one open case."""

    def __init__(self, bundle: ModelBundle, case: Case):
        self.bundle = bundle
        self.case = case
        # Checked in order; the first match answers. Specific topics come first.
        self.topics = [
            (r"\b(hi|hello|hey|help)\b|what can you", self.help),
            (r"synthetic|real data|real bank|paysim|dataset", self.about_data),
            (r"similar|past case|turn(ed)? out|precedent", self.about_similar),
            (r"sender|victim|payer|who sent|customer", self.about_sender),
            (r"recipient|receiver|mule|beneficiary|who (got|received)|network|graph|linked",
             self.about_recipient),
            (r"next|should i|recommend|action|what (do|to do)|block|hold|approve|release",
             self.next_steps),
            (r"accura|reliab|trust|precision|recall|how good|wrong|mistake|false",
             self.about_model),
            (r"really fraud|actually fraud|is (it|this) (a )?fraud|label|confirmed",
             self.about_label),
            (r"red flag|rule|warning|suspicious", self.about_flags),
            (r"less|lower|against|reduce|safe|innocent", self.lowering_reasons),
            (r"why|reason|explain|score|shap|flagged|factor", self.why),
            (r"summar|overview|tell me|report|brief", self.summary),
        ]

    def answer(self, question: str) -> str:
        text = question.strip()
        if not text:
            return self.help()
        found = re.search(r"TX-\d+", text, flags=re.IGNORECASE)
        if found and found.group().upper() != self.case.tx["transaction_id"]:
            return self.other_transaction(found.group().upper())
        for account in re.findall(r"\b[CM]\d+\b", text, flags=re.IGNORECASE):
            account = account.upper()
            if account == self.case.tx["nameOrig"]:
                return self.about_sender()
            if account == self.case.tx["nameDest"]:
                return self.about_recipient()
            return self.other_account(account)
        for pattern, reply in self.topics:
            if re.search(pattern, text, flags=re.IGNORECASE):
                return reply()
        return "I don't have an answer for that. " + self.help()

    # -- answers ------------------------------------------------------------

    def help(self) -> str:
        return (
            "I can explain the score, describe the sender or recipient, compare similar past "
            "payments, suggest next steps, or tell you how reliable the model is. You can also "
            "type a transaction ID (TX-...) or an account number."
        )

    def summary(self) -> str:
        tx = self.case.tx
        return (
            f"**{tx['transaction_id']}** is a {tx['type']} of **{money(tx['amount'])}** from "
            f"{tx['nameOrig']} to {tx['nameDest']} on {when(tx['step'])}. Risk score "
            f"**{tx['risk_score']:.0f} of 100** ({tx['band']}); the model's fraud probability is "
            f"{tx['probability']:.1%}. {BAND_ACTIONS[tx['band']]}"
        )

    def why(self) -> str:
        raising = self.case.reasons.query("shap > 0.05").head(4)
        lines = [f"The score is **{self.case.tx['risk_score']:.0f} of 100**."]
        if raising.empty:
            lines.append("No input pushed the risk up in a meaningful way.")
        else:
            lines.append("These raised the fraud odds most:")
            lines += [self._reason_line(row) for row in raising.itertuples()]
        lowering = self.case.reasons.query("shap < -0.05").head(1)
        if not lowering.empty:
            row = next(lowering.itertuples())
            lines.append(f"\nPulling the other way most: {row.label.lower()} ({row.value}).")
        return "\n".join(lines)

    def lowering_reasons(self) -> str:
        lowering = self.case.reasons.query("shap < -0.05").head(4)
        if lowering.empty:
            return "Nothing about this payment lowered the risk in a meaningful way."
        return "\n".join(
            ["These lowered the fraud odds most:"]
            + [self._reason_line(row) for row in lowering.itertuples()]
        )

    @staticmethod
    def _reason_line(row) -> str:
        return f"- {row.label}: {row.value} (odds {odds_multiplier(row.shap)})"

    def about_flags(self) -> str:
        if not self.case.flags:
            return "None of the simple red-flag rules apply to this payment."
        return "\n".join(["These simple rules apply (they don't change the score):"]
                         + [f"- {flag}" for flag in self.case.flags])

    def about_sender(self) -> str:
        tx, facts = self.case.tx, self.case.sender
        source = ""
        if looks_like_pass_through(self.case):
            noun = "account" if facts["received_from"] == 1 else "accounts"
            source = (
                f"\n\nIt received {money(facts['received_1d'])} from {facts['received_from']} "
                f"{noun} in the 24 hours before this payment. The money may only be passing "
                "through, which is how a mule account behaves."
            )
        if facts["payments"] == 0:
            return (f"{tx['nameOrig']} has no earlier outgoing payments in this data, so there "
                    f"is no normal behaviour to compare with.{source}")
        times = tx["amount"] / max(facts["median"], 0.01)
        compare = (f"This one is {times:,.1f} times the median" if times >= 1.5
                   else "This one is in line with the median or below it")
        known = "has paid" if facts["paid_before"] else "has never paid"
        noun = "payment" if facts["payments"] == 1 else "payments"
        return (
            f"{tx['nameOrig']} made {facts['payments']} earlier outgoing {noun}, with a median of "
            f"{money(facts['median'])} and a largest of {money(facts['largest'])}. {compare}. "
            f"The sender {known} this recipient before.{source}"
        )

    def about_recipient(self) -> str:
        tx, facts = self.case.tx, self.case.recipient
        if facts["merchant"]:
            return (f"{tx['nameDest']} is a merchant. PaySim does not record merchant balances, "
                    "so there is little to check.")
        noun = "sender" if facts["senders_3d"] == 1 else "senders"
        gone = money(facts["value_out_1d"]) if facts["value_out_1d"] else "nothing"
        text = (
            f"In the 3 days up to this payment, {tx['nameDest']} received "
            f"{money(facts['value_in_3d'])} from {facts['senders_3d']} different {noun}, counting "
            f"this one. In the next 24 hours of data, {gone} went out again."
        )
        passed_on = facts["value_out_1d"] >= 0.8 * tx["amount"]
        if facts["senders_3d"] >= 3 and passed_on:
            text += " Collecting from several senders and paying out quickly is typical of a mule."
        elif passed_on:
            text += " Money that leaves this quickly is worth checking."
        return text

    def about_similar(self) -> str:
        facts, tx = self.case.similar, self.case.tx
        if not facts["count"]:
            return "There are no earlier payments of this type to compare with."
        return (
            f"Of the {facts['count']} most similar earlier {tx['type']} payments (by amount and "
            f"share of balance moved), **{facts['frauds']} were fraud**. Across all earlier "
            f"{tx['type']} payments the rate is {facts['base_rate']:.1%}."
        )

    def next_steps(self) -> str:
        tx, steps = self.case.tx, []
        if tx["risk_score"] >= HOLD_SCORE:
            steps.append("Hold the payment while you check.")
        if tx["risk_score"] >= REVIEW_SCORE:
            if looks_like_pass_through(self.case):
                steps.append(f"Treat {tx['nameOrig']} as a possible mule, not a victim: it had "
                             "just received this money. Trace who sent it and contact them.")
            else:
                steps.append(f"Contact {tx['nameOrig']} using details already on file, not "
                             "details from the payment.")
            steps.append(f"Look at where {tx['nameDest']} sent money next. If it is still there, "
                         "ask for a freeze.")
            steps.append("Check other payments to the same recipient on the Network page.")
            steps.append("Write down your decision and the reason for it.")
        elif self.case.recipient["senders_3d"] >= 3 and not self.case.recipient["merchant"]:
            steps.append("The score is below the review threshold, but the recipient collects "
                         "from several senders. Check it on the Network page.")
        else:
            steps.append("No action needed at this score.")
        steps = [f"{n}. {step}" for n, step in enumerate(steps, start=1)]
        return "\n".join(steps) + "\n\nThe score supports your decision. It doesn't make it."

    def about_model(self) -> str:
        m = self.bundle.metadata["metrics"]["XGBoost"]
        return (
            f"In the test period, {m['precision']:.0%} of the payments at or above the review "
            f"threshold were fraud (precision), and the model caught {m['recall']:.0%} of all "
            f"fraud (recall). It missed {m['fn']:,} frauds and raised {m['fp']:,} false alarms "
            f"in {m['tp'] + m['fp'] + m['fn'] + m['tn']:,} payments. This is on synthetic data."
        )

    def about_label(self) -> str:
        if LABEL_COLUMN not in self.case.tx.index or pd.isna(self.case.tx[LABEL_COLUMN]):
            return "There is no label for this payment. The score alone can't confirm fraud."
        label = "fraud" if int(self.case.tx[LABEL_COLUMN]) else "a normal payment"
        return (f"The dataset labels this as **{label}**. That is only known because the data is "
                "simulated. A real analyst would not have this answer.")

    def about_data(self) -> str:
        source = self.bundle.metadata["source"]
        return f"{SYNTHETIC_DATA_NOTICE} Current source: {source['name']}, {source['rows']:,} rows."

    def other_transaction(self, transaction_id: str) -> str:
        match = self.bundle.scored[self.bundle.scored["transaction_id"] == transaction_id]
        if match.empty:
            return (f"{transaction_id} is not in the test period, so it has no risk score. Only "
                    "test-period payments are scored, because the model has not seen them before.")
        tx = match.iloc[0]
        return (f"{transaction_id} is a {tx['type']} of {money(tx['amount'])} from "
                f"{tx['nameOrig']} to {tx['nameDest']}, with a risk score of "
                f"{tx['risk_score']:.0f} ({tx['band']}). Open it from the queue for details.")

    def other_account(self, account: str) -> str:
        history = self.bundle.history
        sent = history[history["nameOrig"] == account]
        received = history[history["nameDest"] == account]
        if sent.empty and received.empty:
            return f"I can't find {account} in the data."
        return (f"{account} appears as sender in {len(sent):,} transactions "
                f"({money(sent['amount'].sum())} in total) and as recipient in "
                f"{len(received):,} ({money(received['amount'].sum())}).")

    def case_notes(self) -> str:
        """A Markdown summary of the case for download."""
        parts = [
            f"# Case notes: {self.case.tx['transaction_id']}",
            self.summary(),
            "## Why the model gave this score", self.why(),
            "## Red flags", self.about_flags(),
            "## Sender", self.about_sender(),
            "## Recipient", self.about_recipient(),
            "## Similar past payments", self.about_similar(),
            "## Suggested next steps", self.next_steps(),
            "## About this data", self.about_data(),
        ]
        return "\n\n".join(parts) + "\n"
