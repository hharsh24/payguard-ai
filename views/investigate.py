"""Investigate: pick a payment from the queue, see why it was flagged, ask questions."""

import streamlit as st

from payguard import charts, graph
from payguard.assistant import SUGGESTED_QUESTIONS, Assistant, build_case
from payguard.config import BAND_ACTIONS, BANDS, TRANSACTION_TYPES
from payguard.ui import COLUMNS, QUEUE_COLUMNS, get_bundle, score_heading, synthetic_notice

QUEUE_LIMIT = 500

bundle = get_bundle()
st.title("Investigate payments")

# -- Queue ------------------------------------------------------------------
f1, f2, f3 = st.columns([2, 2, 3])
bands = f1.multiselect("Risk band", BANDS[::-1], default=["Hold", "Review"])
types = f2.multiselect("Type", TRANSACTION_TYPES, placeholder="All types")
search = f3.text_input("Transaction or account", placeholder="TX-0096841 or C618197286").strip()

queue = bundle.scored
if search:  # a search looks at every scored payment, whatever the other filters say
    term = search.upper()
    queue = queue[(queue["transaction_id"] == term) | (queue["nameOrig"] == term)
                  | (queue["nameDest"] == term)]
else:
    queue = queue[queue["band"].isin(bands)]
    if types:
        queue = queue[queue["type"].isin(types)]
queue = queue.sort_values("risk_score", ascending=False)

if queue.empty:
    st.info("No scored payments match. Check the ID, or choose more risk bands. "
            "Only test-period payments have a score.")
    st.stop()

shown = queue.head(QUEUE_LIMIT)
event = st.dataframe(
    shown[QUEUE_COLUMNS], column_config=COLUMNS, hide_index=True, width="stretch", height=260,
    on_select="rerun", selection_mode="single-row", key=f"queue-{search}-{bands}-{types}",
)
note = f"{len(queue):,} payments, highest risk first. Select a row to open it."
if len(queue) > QUEUE_LIMIT:
    note = f"Showing the {QUEUE_LIMIT} riskiest of {len(queue):,} payments. Select a row to open it."
st.caption(note)

rows = event.selection.rows
tx = shown.iloc[rows[0] if rows and rows[0] < len(shown) else 0]
case = build_case(bundle, tx)
assistant = Assistant(bundle, case)

# -- Case -------------------------------------------------------------------
st.divider()
st.header(tx["transaction_id"])
st.write(f"{tx['type']} of **{tx['amount']:,.2f}** from {tx['nameOrig']} to {tx['nameDest']}")

left, right = st.columns([3, 2], gap="large")
with left:
    score_heading(tx)
    st.write(BAND_ACTIONS[tx["band"]])
    st.markdown("**What moved the score**")
    st.plotly_chart(charts.explanation(case.reasons), width="stretch")
    if case.flags:
        st.markdown("**Red flags**")
        st.markdown("\n".join(f"- {flag}" for flag in case.flags))
        st.caption("Simple rules, shown for context. They don't change the score.")

with right:
    st.subheader("Investigation assistant")
    st.caption("Answers come from this case's data using fixed rules. It is not a language model.")
    chats = st.session_state.setdefault("chats", {})
    messages = chats.setdefault(
        tx["transaction_id"], [("assistant", assistant.summary())])

    chat = st.container(height=400)  # reserved first, filled after the question is known
    typed = st.chat_input("Ask about this payment", key="question")
    clicked = None
    with st.container(horizontal=True, gap="small"):
        for number, text in enumerate(SUGGESTED_QUESTIONS):
            if st.button(text, key=f"ask-{number}", type="tertiary"):
                clicked = text
    question = typed or clicked
    if question:
        messages += [("user", question), ("assistant", assistant.answer(question))]
    with chat:
        for role, text in messages:
            st.chat_message(role).markdown(text)
    if st.button("Ask the Gemini agent about this payment", icon=":material/forum:"):
        st.session_state["agent_question"] = (
            f"How risky is {tx['transaction_id']}, why, and what should I do next?")
        st.switch_page("views/agent.py")
    st.download_button("Download case notes", assistant.case_notes(), mime="text/markdown",
                       file_name=f"{tx['transaction_id']}.md", icon=":material/download:")

history_tab, network_tab, label_tab = st.tabs(
    ["Account history", "Linked accounts", "Simulator's answer"])
with history_tab:
    for role, account in (("Sender", tx["nameOrig"]), ("Recipient", tx["nameDest"])):
        history = bundle.history
        related = history[(history["nameOrig"] == account) | (history["nameDest"] == account)]
        st.markdown(f"**{role} {account}**: {len(related):,} transactions, newest first")
        st.dataframe(
            related.iloc[::-1].head(100)[["transaction_id", "step", "type", "amount",
                                          "nameOrig", "nameDest"]],
            column_config=COLUMNS, hide_index=True, width="stretch",
            height=min(38 * (min(len(related), 100) + 1), 240),
        )
with network_tab:
    payments = graph.neighbourhood(bundle.scored, tx["nameDest"], hops=2)
    if payments.empty:
        st.info("The recipient is not linked to other customer accounts in the test period.")
    else:
        st.plotly_chart(charts.network(graph.build_graph(payments), focus=tx["nameDest"]),
                        width="stretch")
        st.caption("Transfers and cash-outs within two steps of the recipient, up to 40 accounts.")
with label_tab:
    st.write("Simulated data comes with the right answer. Decide first, then check.")
    if st.toggle("Show the label", key=f"label-{tx['transaction_id']}"):
        st.markdown(assistant.about_label())

synthetic_notice()
