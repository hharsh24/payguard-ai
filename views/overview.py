"""Overview: what needs attention, and how well the model did."""

import streamlit as st

from payguard import charts
from payguard.config import REVIEW_SCORE
from payguard.ui import (
    COLUMNS,
    QUEUE_COLUMNS,
    few_frauds_warning,
    get_bundle,
    risk_ruler,
    synthetic_notice,
)

bundle = get_bundle()
scored = bundle.scored
metrics = bundle.metadata["metrics"]["XGBoost"]
alerts = scored[scored["risk_score"] >= REVIEW_SCORE]
fraud = scored["isFraud"] == 1
days = (scored["step"] - 1) // 24 + 1

st.title(f"{len(alerts):,} of {len(scored):,} payments need a decision")
st.write(
    f"These are the newest payments in the data (days {days.min()} to {days.max()}). "
    "The model was trained on earlier days and had not seen them."
)
few_frauds_warning(bundle)
risk_ruler(counts=scored["band"].value_counts().to_dict())

fraud_value = scored.loc[fraud, "amount"].sum()
caught_value = alerts.loc[alerts["isFraud"] == 1, "amount"].sum()
a, b, c, d = st.columns(4)
a.metric("Fraud caught", f"{metrics['recall']:.0%}",
         help="Recall: share of fraudulent payments at or above the review threshold.")
b.metric("Alerts that were right", f"{metrics['precision']:.0%}",
         help="Precision: share of flagged payments that were fraud.")
c.metric("Fraud value caught", f"{caught_value / fraud_value:.0%}" if fraud_value else "n/a",
         help="Same as fraud caught, but weighted by amount.")
d.metric("Frauds missed", f"{metrics['fn']:,}",
         help="Fraudulent payments below the review threshold.")

left, right = st.columns([2, 3], gap="large")
with left:
    st.subheader("Alerts per day")
    st.plotly_chart(charts.alerts_per_day(scored), width="stretch")
with right:
    st.subheader("Look at these first")
    st.dataframe(
        alerts.sort_values("risk_score", ascending=False).head(6)[QUEUE_COLUMNS],
        column_config=COLUMNS, hide_index=True, width="stretch",
    )
    st.page_link("views/investigate.py", label="Open the full queue", icon=":material/search:")

synthetic_notice()
