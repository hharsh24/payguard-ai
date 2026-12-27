"""Data and training: see what the model learned from, or train it on other data."""

import pandas as pd
import streamlit as st

from payguard.config import RANDOM_SEED
from payguard.data import generate_transactions, load_csv
from payguard.scoring import is_trained
from payguard.training import train_and_save
from payguard.ui import COLUMNS, get_bundle, synthetic_notice

st.title("Data and training")
if message := st.session_state.pop("trained", None):
    st.success(message)

with st.expander("Train a new model", expanded=not is_trained(), icon=":material/model_training:"):
    choice = st.radio("Data", ["Simulate transactions", "Use a PaySim CSV"], horizontal=True)
    upload = None
    if choice == "Simulate transactions":
        a, b = st.columns(2)
        rows = a.slider("Transactions", 50_000, 300_000, 100_000, 10_000)
        seed = b.number_input("Random seed", 0, 1_000_000, RANDOM_SEED,
                              help="The same seed always gives the same data.")
    else:
        seed = RANDOM_SEED
        upload = st.file_uploader("PaySim CSV with an isFraud column", type="csv")
        max_rows = st.select_slider(
            "Use at most this many rows", [100_000, 250_000, 500_000, 1_000_000], value=250_000,
            format_func=lambda n: f"{n:,}", help="Larger files are sampled at random.")
        st.caption("For the full 470 MB file, `python run_pipeline.py --csv <file>` needs less "
                   "memory than uploading it here.")
    if is_trained():
        st.caption("Training replaces the current model and its results.")
    ready = choice == "Simulate transactions" or upload is not None
    if st.button("Train", type="primary", disabled=not ready):
        bar = st.progress(0.0, "Preparing the data")
        try:
            if upload is not None:
                frame, report = load_csv(upload, max_rows=max_rows)
                source = {"kind": "csv", "name": upload.name, "rows": len(frame),
                          "notes": report.notes}
            else:
                frame = generate_transactions(rows, seed=int(seed))
                source = {"kind": "simulated", "name": "Built-in PaySim-style generator",
                          "rows": len(frame), "notes": []}
            result = train_and_save(frame, source, seed=int(seed),
                                    progress=lambda f, text: bar.progress(f, text))
        except (ValueError, pd.errors.ParserError, UnicodeDecodeError) as error:
            bar.empty()
            st.error(f"Training stopped. {error}")
        else:
            st.session_state["trained"] = (
                f"Trained on {result['splits']['train']['rows']:,} transactions. PR-AUC in the "
                f"test period: {result['metrics']['XGBoost']['pr_auc']:.3f}.")
            st.session_state.pop("chats", None)  # old chats belong to the old data
            st.rerun()

if not is_trained():
    st.stop()

bundle = get_bundle()
meta, history = bundle.metadata, bundle.history
source = meta["source"]
st.subheader("Current model")
st.write(f"{source['name']}, {source['rows']:,} transactions. "
         f"Trained {meta['created'].replace('T', ' at ')}.")
for note in source.get("notes", []):
    st.caption(note)

st.dataframe(
    pd.DataFrame([
        {"Period": label, "Hours": f"{s['first_step']} to {s['last_step']}",
         "Transactions": s["rows"], "Fraud": s["frauds"], "Fraud rate": s["frauds"] / s["rows"]}
        for label, s in (("Training (oldest)", meta["splits"]["train"]),
                         ("Validation", meta["splits"]["validation"]),
                         ("Test (newest)", meta["splits"]["test"]))
    ]),
    hide_index=True, width="stretch",
    column_config={"Transactions": st.column_config.NumberColumn(format="localized"),
                   "Fraud rate": st.column_config.NumberColumn(format="percent")},
)

left, right = st.columns(2, gap="large")
with left:
    st.subheader("By type")
    by_type = history.groupby("type").agg(
        Transactions=("isFraud", "size"), Fraud=("isFraud", "sum"), Rate=("isFraud", "mean"),
        Median=("amount", "median")).sort_values("Transactions", ascending=False)
    st.dataframe(
        by_type.rename_axis("Type").reset_index(), hide_index=True, width="stretch",
        column_config={
            "Transactions": st.column_config.NumberColumn(format="localized"),
            "Rate": st.column_config.NumberColumn("Fraud rate", format="percent"),
            "Median": st.column_config.NumberColumn("Median amount", format="localized")},
    )
with right:
    st.subheader("Sample")
    only_fraud = st.toggle("Only fraud")
    sample = history[history["isFraud"] == 1] if only_fraud else history
    st.dataframe(
        sample.head(200)[["transaction_id", "step", "type", "amount", "oldbalanceOrg",
                          "newbalanceOrig", "nameOrig", "nameDest", "isFraud"]],
        column_config=COLUMNS, hide_index=True, width="stretch", height=280)

synthetic_notice()
