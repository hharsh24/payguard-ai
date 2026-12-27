"""Network: groups of accounts linked by flagged payments, and accounts that collect money."""

import pandas as pd
import streamlit as st

from payguard import charts, graph
from payguard.ui import get_bundle, synthetic_notice


@st.cache_data(show_spinner="Building the graph", max_entries=1)
def analyse(created: str) -> tuple[list[dict], pd.DataFrame]:
    scored = get_bundle().scored
    return graph.suspicious_groups(scored), graph.recipient_signals(scored)


bundle = get_bundle()
groups, recipients = analyse(bundle.metadata["created"])

st.title("Linked accounts")
st.write("Stolen money usually passes through several accounts. This page links customer accounts "
         "by their transfers and cash-outs in the test period.")

groups_tab, recipients_tab, search_tab = st.tabs(
    ["Suspicious groups", "Accounts that collect money", "Look up an account"])

with groups_tab:
    if not groups:
        st.info("No three or more accounts are linked by flagged payments in this data.")
    else:
        table = pd.DataFrame(groups)
        table["days"] = [f"{(g['first_step'] - 1) // 24 + 1} to {(g['last_step'] - 1) // 24 + 1}"
                         for g in groups]
        columns = ["name", "accounts", "payments", "value", "hub", "hub_senders", "days"]
        if "fraud_share" in table:
            columns.append("fraud_share")
        event = st.dataframe(
            table[columns], hide_index=True, width="stretch", height=250,
            on_select="rerun", selection_mode="single-row", key="groups",
            column_config={
                "name": "Group", "accounts": "Accounts", "payments": "Flagged payments",
                "value": st.column_config.NumberColumn("Value", format="localized"),
                "hub": st.column_config.TextColumn(
                    "Main collector", help="The account paid by the most senders in the group"),
                "hub_senders": "Its senders", "days": "Days",
                "fraud_share": st.column_config.NumberColumn(
                    "Labelled fraud", format="percent",
                    help="Share of these payments the simulator labels as fraud. A real analyst "
                         "would not have this."),
            },
        )
        rows = event.selection.rows
        group = groups[rows[0] if rows and rows[0] < len(groups) else 0]
        st.subheader(group["name"])
        members = set(group["members"])
        moves = graph.account_payments(bundle.scored)
        inside = moves[moves["nameOrig"].isin(members) & moves["nameDest"].isin(members)]
        if len(members) > 60:
            st.info("This group is large. The chart shows the 40 accounts closest to its main "
                    "collector.")
            inside = graph.neighbourhood(inside, group["hub"], hops=3)
        st.plotly_chart(charts.network(graph.build_graph(inside), focus=group["hub"]),
                        width="stretch")
        st.caption("Bigger dots received more money. The dark blue dot is the main collector. "
                   "Hover over an arrow for the amount.")

with recipients_tab:
    st.write("A mule account often collects from several senders and passes the money on quickly.")
    st.dataframe(
        recipients[recipients["flagged_in"] > 0].head(200)[
            ["account", "flagged_in", "senders", "value_in", "passed_on", "recipients",
             "highest_score"]],
        hide_index=True, width="stretch", height=420,
        column_config={
            "account": "Account", "flagged_in": "Flagged payments in", "senders": "Senders",
            "value_in": st.column_config.NumberColumn("Received", format="localized"),
            "passed_on": st.column_config.NumberColumn(
                "Passed on", format="percent",
                help="Money sent on as a share of money received, capped at 100%"),
            "recipients": "Recipients",
            "highest_score": st.column_config.NumberColumn("Highest score", format="%.0f"),
        },
    )

with search_tab:
    account = st.text_input("Account number", placeholder=groups[0]["hub"] if groups else "C...",
                            key="account").strip().upper()
    if account:
        payments = graph.neighbourhood(bundle.scored, account)
        if payments.empty:
            st.info(f"{account} has no transfers or cash-outs in the test period.")
        else:
            st.plotly_chart(charts.network(graph.build_graph(payments), focus=account),
                            width="stretch")
            st.caption("Payments within two steps, up to 40 accounts, riskiest links first.")

if bundle.metadata["source"]["kind"] == "simulated":
    st.caption("The built-in generator plants groups of mule accounts. Finding them shows that the "
               "method works, not that it would find real criminal groups.")
synthetic_notice()
