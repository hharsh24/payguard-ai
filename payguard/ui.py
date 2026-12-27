"""Small pieces shared by the dashboard pages."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from payguard.charts import BAND_COLORS
from payguard.config import (
    ARTIFACTS_DIR,
    BANDS,
    FEW_TEST_FRAUDS,
    HOLD_SCORE,
    REVIEW_SCORE,
    SYNTHETIC_DATA_NOTICE,
    WATCH_SCORE,
)
from payguard.scoring import ModelBundle, is_trained, load_bundle

BAND_RANGES = {
    "Low": (0, WATCH_SCORE),
    "Watch": (WATCH_SCORE, REVIEW_SCORE),
    "Review": (REVIEW_SCORE, HOLD_SCORE),
    "Hold": (HOLD_SCORE, 100),
}

# Table column formats, reused so every table reads the same way.
COLUMNS = {
    "transaction_id": st.column_config.TextColumn("Transaction"),
    "risk_score": st.column_config.ProgressColumn(
        "Risk score", min_value=0, max_value=100, format="%.0f"),
    "band": st.column_config.TextColumn("Band"),
    "probability": st.column_config.NumberColumn("Fraud probability", format="percent"),
    "step": st.column_config.NumberColumn("Hour", help="Hours since the simulation started"),
    "type": st.column_config.TextColumn("Type"),
    "amount": st.column_config.NumberColumn("Amount", format="localized"),
    "nameOrig": st.column_config.TextColumn("Sender"),
    "nameDest": st.column_config.TextColumn("Recipient"),
    "isFraud": st.column_config.CheckboxColumn("Labelled fraud"),
}
QUEUE_COLUMNS = ["transaction_id", "risk_score", "band", "type", "amount",
                 "nameOrig", "nameDest", "step"]


@st.cache_resource(max_entries=1, show_spinner="Loading the model")
def _load(saved_at: int) -> ModelBundle:
    return load_bundle()


def get_bundle() -> ModelBundle:
    """The trained model and its data. Shows what to do if there is none yet."""
    if not is_trained():
        st.title("No trained model yet")
        st.write("Train one on the Data and training page. With the built-in simulated data it "
                 "usually takes under a minute.")
        st.page_link("views/data_training.py", label="Go to Data and training",
                     icon=":material/database:")
        st.stop()
    try:
        # The file time is part of the cache key, so a new training run is picked up.
        return _load((ARTIFACTS_DIR / "metadata.json").stat().st_mtime_ns)
    except Exception as error:
        st.error(f"The saved model could not be loaded: {error}")
        st.write("Train it again on the Data and training page, or run `python run_pipeline.py`.")
        st.page_link("views/data_training.py", label="Go to Data and training",
                     icon=":material/database:")
        st.stop()


def synthetic_notice() -> None:
    st.caption(SYNTHETIC_DATA_NOTICE)


def few_frauds_warning(bundle: ModelBundle) -> None:
    frauds = bundle.metadata["splits"]["test"]["frauds"]
    if frauds < FEW_TEST_FRAUDS:
        st.warning(f"The test period has only {frauds} frauds, so these results could change a "
                   "lot by chance. Train on more data for a fairer picture.")


def risk_ruler(score: float | None = None, counts: dict[str, int] | None = None) -> None:
    """The 0-100 risk scale with its two decision points.

    With ``score`` it marks one payment. With ``counts`` it shows how many payments fall
    in each band.
    """
    parts = []
    for band in BANDS:
        low, high = BAND_RANGES[band]
        active = score is None or low <= score < high or (band == "Hold" and score >= high)
        under = f"{counts.get(band, 0):,}" if counts else ""
        parts.append(
            f'<div style="flex:{high - low};min-width:0">'
            f'<div style="height:14px;border-radius:3px;background:{BAND_COLORS[band]};'
            f'opacity:{1 if active else 0.25}"></div>'
            f'<div style="font-size:0.85rem;margin-top:6px;font-weight:{600 if active else 400};'
            f'opacity:{1 if active else 0.65}">{band}</div>'
            + (f'<div style="font-size:1.5rem;font-weight:600;line-height:1.2">{under}</div>'
               if counts else f'<div style="font-size:0.8rem;opacity:0.65">{low} to {high}</div>')
            + "</div>"
        )
    marker = ""
    if score is not None:
        # Keep the marker inside the box at both ends of the scale.
        position = min(max(float(score), 1.0), 99.0)
        marker = (
            f'<div style="position:relative;height:16px"><div style="position:absolute;'
            f"left:{position}%;transform:translateX(-50%);width:0;height:0;"
            "border-left:8px solid transparent;border-right:8px solid transparent;"
            'border-top:12px solid currentColor"></div></div>'
        )
    label = (f"Risk score {score:.0f} of 100" if score is not None
             else "Payments in each risk band")
    st.markdown(
        f'<div role="img" aria-label="{label}" style="margin:0.25rem 0 1rem">{marker}'
        f'<div style="display:flex;gap:2px">{"".join(parts)}</div></div>',
        unsafe_allow_html=True,
    )


def score_heading(tx: pd.Series) -> None:
    st.subheader(f"Risk score {tx['risk_score']:.0f}, {tx['band'].lower()}")
    risk_ruler(score=float(tx["risk_score"]))
    st.write(f"The model puts the chance of fraud at **{tx['probability']:.1%}**.")
