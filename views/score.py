"""Score a payment: type one in, or upload a file."""

import pandas as pd
import streamlit as st

from payguard import charts
from payguard.config import BAND_ACTIONS, TRANSACTION_TYPES
from payguard.data import load_csv
from payguard.explain import explain_transaction
from payguard.scoring import red_flags
from payguard.ui import COLUMNS, QUEUE_COLUMNS, get_bundle, score_heading, synthetic_notice

# Example payments, an idea from aldeeian/fraud-detection-ml.
EXAMPLES = {
    "Account takeover": dict(kind="TRANSFER", amount=182_000.0, old_sender=190_000.0,
                             old_recipient=2_500.0, hour=2),
    "Everyday purchase": dict(kind="PAYMENT", amount=640.0, old_sender=18_000.0,
                              old_recipient=0.0, hour=13),
    "Theft that looks normal": dict(kind="TRANSFER", amount=3_200.0, old_sender=21_000.0,
                                    old_recipient=9_000.0, hour=15),
}

bundle = get_bundle()
st.title("Score a payment")
one_tab, file_tab = st.tabs(["One payment", "A file"])

with one_tab:
    for name, value in EXAMPLES["Account takeover"].items():
        st.session_state.setdefault(f"in_{name}", value)

    def fill(example: str) -> None:
        for name, value in EXAMPLES[example].items():
            st.session_state[f"in_{name}"] = value
        st.session_state["in_manual"] = False

    st.write("Start from an example, then change anything. The score updates as you go.")
    for column, example in zip(st.columns(3), EXAMPLES):
        column.button(example, on_click=fill, args=(example,), width="stretch")

    left, right = st.columns([2, 3], gap="large")
    with left:
        kind = st.selectbox("Type", TRANSACTION_TYPES, key="in_kind")
        amount = st.number_input("Amount", min_value=0.01, step=100.0, key="in_amount")
        hour = st.slider("Hour of day", 0, 23, key="in_hour")
        old_sender = st.number_input("Sender balance before", min_value=0.0, step=100.0,
                                     key="in_old_sender")
        old_recipient = st.number_input("Recipient balance before", min_value=0.0, step=100.0,
                                        key="in_old_recipient")
        # Balances after the payment follow from the amount unless the user overrides them.
        direction = 1 if kind == "CASH_IN" else -1
        to_merchant = kind in ("PAYMENT", "DEBIT")
        new_sender = max(old_sender + direction * amount, 0.0)
        new_recipient = 0.0 if to_merchant else max(old_recipient - direction * amount, 0.0)
        if st.checkbox("Enter the balances after the payment myself", key="in_manual"):
            new_sender = st.number_input("Sender balance after", min_value=0.0, value=new_sender)
            new_recipient = st.number_input("Recipient balance after", min_value=0.0,
                                            value=new_recipient, disabled=to_merchant)

    payment = pd.DataFrame([{
        "transaction_id": "NEW", "step": hour + 1, "type": kind, "amount": amount,
        "nameOrig": "C0", "oldbalanceOrg": old_sender, "newbalanceOrig": new_sender,
        "nameDest": "M0" if to_merchant else "C1",
        "oldbalanceDest": 0.0 if to_merchant else old_recipient, "newbalanceDest": new_recipient,
    }])
    tx = bundle.score(payment).iloc[0]
    with right:
        score_heading(tx)
        st.write(BAND_ACTIONS[tx["band"]])
        reasons = explain_transaction(bundle.model, tx, bundle.features(payment))
        st.plotly_chart(charts.explanation(reasons), width="stretch")
        flags = red_flags(tx, bundle.metadata["high_amount_limit"])
        if flags:
            st.markdown("**Red flags**\n" + "\n".join(f"- {flag}" for flag in flags))
        opinions = bundle.second_opinions(payment)
        st.markdown("**What the comparison models would do**\n" + "\n".join(
            f"- {name}: {'send to review' if flagged else 'let it through'}"
            for name, flagged in opinions.items()))

with file_tab:
    st.write("Upload a CSV with the PaySim columns. A fraud label is not needed. Files with more "
             "than 200,000 rows are sampled.")
    upload = st.file_uploader("Transactions (CSV)", type="csv")
    if upload is not None:
        try:
            frame, report = load_csv(upload, max_rows=200_000, need_label=False)
        except (ValueError, pd.errors.ParserError, UnicodeDecodeError) as error:
            st.error(f"This file could not be scored. {error}")
        else:
            for text in report.notes:
                st.warning(text)
            result = bundle.score(frame).sort_values("risk_score", ascending=False)
            flagged = result["band"].isin(["Review", "Hold"]).sum()
            st.subheader(f"{flagged:,} of {len(result):,} payments need a decision")
            st.dataframe(result[QUEUE_COLUMNS].head(500), column_config=COLUMNS, hide_index=True,
                         width="stretch")
            st.download_button("Download all scores", result.to_csv(index=False),
                               file_name="payguard_scores.csv", mime="text/csv",
                               icon=":material/download:")

synthetic_notice()
