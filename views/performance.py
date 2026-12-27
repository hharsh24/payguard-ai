"""Model performance: comparison, threshold trade-off, drivers and blind spots."""

import pandas as pd
import streamlit as st

from payguard import charts
from payguard.evaluation import counts_at
from payguard.explain import LABELS
from payguard.training import MODEL_COLUMNS
from payguard.ui import few_frauds_warning, get_bundle, synthetic_notice

PATTERN_NAMES = {
    "takeover": "Account takeover",
    "layering": "Mule to mule transfer",
    "cash_out": "Cash-out by a mule",
    "stealth": "Theft that looks normal",
}

bundle = get_bundle()
meta, scored = bundle.metadata, bundle.scored
metrics, test = meta["metrics"], meta["splits"]["test"]

st.title("Model performance")
st.write(f"Measured once on the newest {test['rows']:,} payments, {test['frauds']:,} of them fraud "
         f"({test['frauds'] / test['rows']:.2%}). The models did not see this period.")
few_frauds_warning(bundle)

compare_tab, threshold_tab, drivers_tab, blind_tab = st.tabs(
    ["Compare models", "Alert threshold", "What the model uses", "What it misses"])

with compare_tab:
    rows = [{"Model": name, "PR-AUC": m["pr_auc"], "ROC-AUC": m["roc_auc"],
             "Precision": m["precision"], "Recall": m["recall"], "F1": m["f1"],
             "Caught": m["tp"], "Missed": m["fn"], "False alarms": m["fp"]}
            for name, m in metrics.items()]
    rule = meta["simple_rule_test"]
    rows.append({"Model": "Rule: transfers above 200,000", "Precision": rule["precision"],
                 "Recall": rule["recall"], "F1": rule["f1"], "Caught": rule["tp"],
                 "Missed": rule["fn"], "False alarms": rule["fp"]})
    share = st.column_config.NumberColumn(format="%.3f")
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch",
                 column_config={c: share for c in ("PR-AUC", "ROC-AUC", "Precision",
                                                   "Recall", "F1")})
    st.caption("Fraud is rare, so PR-AUC is the number to compare. ROC-AUC looks high even for weak "
               "models. Each model's alert threshold was chosen on the validation period.")
    left, right = st.columns(2, gap="large")
    with left:
        st.subheader("Precision and recall")
        st.plotly_chart(charts.precision_recall(scored, MODEL_COLUMNS, metrics), width="stretch")
    with right:
        st.subheader("ROC")
        st.plotly_chart(charts.roc(scored, MODEL_COLUMNS, metrics), width="stretch")

with threshold_tab:
    review = bundle.thresholds["review"]
    st.write(f"A lower threshold catches more fraud and raises more false alarms. The app uses "
             f"**{review:.3f}** for review and **{bundle.thresholds['hold']:.3f}** for hold.")
    left, right = st.columns([3, 1], gap="large")
    threshold = left.slider("Fraud probability that triggers an alert", 0.01, 0.99,
                            min(max(round(review, 2), 0.01), 0.99), 0.01)
    cost = right.number_input("Cost of one review", min_value=0.0, value=15.0, step=5.0)
    c = counts_at(scored["isFraud"], scored["p_xgboost"], threshold)
    a, b, d, e = st.columns(4)
    a.metric("Fraud caught", f"{c['tp']:,} of {c['tp'] + c['fn']:,}")
    b.metric("False alarms", f"{c['fp']:,}")
    d.metric("Precision", f"{c['precision']:.0%}")
    e.metric("Recall", f"{c['recall']:.0%}")

    frauds = scored[scored["isFraud"] == 1]
    hit = frauds["p_xgboost"] >= threshold
    a, b, d, _ = st.columns(4)
    a.metric("Fraud value caught", f"{frauds.loc[hit, 'amount'].sum():,.0f}")
    b.metric("Fraud value missed", f"{frauds.loc[~hit, 'amount'].sum():,.0f}")
    d.metric("Review cost", f"{(c['tp'] + c['fp']) * cost:,.0f}")

    st.dataframe(
        pd.DataFrame({"": ["Really normal", "Really fraud"],
                      "Let through": [c["tn"], c["fn"]], "Flagged": [c["fp"], c["tp"]]}),
        hide_index=True, width="content",
    )
    st.caption("Amounts are in the simulation's own currency units, and the review cost is your "
               "assumption. Exploring here is for learning: picking a threshold because it looks "
               "best on the test period would make the results too optimistic.")

with drivers_tab:
    st.write("Average size of each input's effect on the score across the test period (SHAP).")
    st.plotly_chart(charts.importance(meta["importance"], LABELS), width="stretch")
    st.caption("This shows what the model relies on, not what causes fraud. Balances after the "
               "payment are only known once it is processed, so this setup suits checks made "
               "right after a payment rather than before it.")

with blind_tab:
    if meta["recall_by_pattern"]:
        st.write("The generator plants four kinds of fraud. This is how much of each kind reached "
                 "the review threshold.")
        st.plotly_chart(charts.caught_by_pattern(meta["recall_by_pattern"], PATTERN_NAMES),
                        width="stretch")
        st.caption("Theft that looks normal is planted to have ordinary amounts and balances, so a "
                   "model that sees one payment at a time has almost nothing to go on.")
    else:
        st.info("This data doesn't say how each fraud was carried out, so there is no breakdown.")
    st.subheader("Largest frauds the model missed")
    missed = scored[(scored["isFraud"] == 1) & (scored["p_xgboost"] < bundle.thresholds["review"])]
    st.dataframe(
        missed.sort_values("amount", ascending=False).head(10)[
            ["transaction_id", "type", "amount", "risk_score", "nameOrig", "nameDest"]],
        hide_index=True, width="stretch",
        column_config={
            "transaction_id": "Transaction", "type": "Type", "nameOrig": "Sender",
            "nameDest": "Recipient",
            "amount": st.column_config.NumberColumn("Amount", format="localized"),
            "risk_score": st.column_config.NumberColumn("Risk score", format="%.0f"),
        },
    )

synthetic_notice()
