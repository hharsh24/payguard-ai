"""Basic graph analysis: accounts are dots, payments between them are arrows.

The graph is a separate investigation aid. It does not feed the model or change a risk
score. It uses risk scores, never the fraud label; the label only appears in the column
that checks how good a group was.
"""

from __future__ import annotations

import networkx as nx
import pandas as pd

from payguard.config import FRAUD_PRONE_TYPES, LABEL_COLUMN, REVIEW_SCORE


def account_payments(df: pd.DataFrame) -> pd.DataFrame:
    """Payments that move money from one customer account to another."""
    return df[df["type"].isin(FRAUD_PRONE_TYPES)]


def recipient_signals(scored: pd.DataFrame) -> pd.DataFrame:
    """One row per receiving account, with the signs of a mule account.

    Mule accounts tend to collect from several senders and pass the money on.
    """
    moves = account_payments(scored)
    moves = moves.assign(
        flagged=moves["risk_score"] >= REVIEW_SCORE,
        flagged_value=moves["amount"].where(moves["risk_score"] >= REVIEW_SCORE, 0.0),
    )
    incoming = moves.groupby("nameDest").agg(
        senders=("nameOrig", "nunique"),
        value_in=("amount", "sum"),
        flagged_in=("flagged", "sum"),
        flagged_value_in=("flagged_value", "sum"),
        highest_score=("risk_score", "max"),
    )
    outgoing = moves.groupby("nameOrig").agg(
        recipients=("nameDest", "nunique"), value_out=("amount", "sum")
    )
    table = incoming.join(outgoing).fillna({"recipients": 0, "value_out": 0.0})
    table["recipients"] = table["recipients"].astype(int)
    table["passed_on"] = (table["value_out"] / table["value_in"]).clip(upper=1.0)
    table = table.sort_values(["flagged_in", "flagged_value_in"], ascending=False)
    return table.rename_axis("account").reset_index()


def suspicious_groups(scored: pd.DataFrame, min_accounts: int = 3) -> list[dict]:
    """Accounts linked to each other by flagged payments, largest value first.

    These are the connected components of the graph made of flagged payments only.
    """
    moves = account_payments(scored)
    flagged = moves[moves["risk_score"] >= REVIEW_SCORE]
    graph = nx.Graph()
    graph.add_edges_from(zip(flagged["nameOrig"], flagged["nameDest"]))

    groups = []
    for accounts in nx.connected_components(graph):
        if len(accounts) < min_accounts:
            continue
        payments = flagged[flagged["nameOrig"].isin(accounts)]
        senders = payments.groupby("nameDest")["nameOrig"].nunique()
        group = {
            "accounts": len(accounts),
            "payments": len(payments),
            "value": float(payments["amount"].sum()),
            "hub": str(senders.idxmax()),
            "hub_senders": int(senders.max()),
            "first_step": int(payments["step"].min()),
            "last_step": int(payments["step"].max()),
            "members": sorted(accounts),
        }
        if LABEL_COLUMN in payments:
            group["fraud_share"] = float(payments[LABEL_COLUMN].mean())
        groups.append(group)
    groups.sort(key=lambda g: g["value"], reverse=True)
    for number, group in enumerate(groups, start=1):
        group["name"] = f"Group {number}"
    return groups


def neighbourhood(
    df: pd.DataFrame, account: str, hops: int = 2, max_accounts: int = 40
) -> pd.DataFrame:
    """Payments within ``hops`` steps of an account, riskiest first if there are too many."""
    moves = account_payments(df)
    known = {account}
    for _ in range(hops):
        near = moves[moves["nameOrig"].isin(known) | moves["nameDest"].isin(known)]
        near = near.sort_values("risk_score", ascending=False)
        for sender, recipient in zip(near["nameOrig"], near["nameDest"]):
            new = {sender, recipient} - known
            if len(known) + len(new) <= max_accounts:
                known |= new
    return moves[moves["nameOrig"].isin(known) & moves["nameDest"].isin(known)]


def build_graph(payments: pd.DataFrame) -> nx.DiGraph:
    """Combine payments between the same two accounts into one arrow."""
    graph = nx.DiGraph()
    grouped = payments.groupby(["nameOrig", "nameDest"]).agg(
        value=("amount", "sum"), count=("amount", "size"), score=("risk_score", "max")
    )
    for (sender, recipient), row in grouped.iterrows():
        graph.add_edge(sender, recipient, value=float(row["value"]),
                       count=int(row["count"]), score=float(row["score"]))
    return graph
