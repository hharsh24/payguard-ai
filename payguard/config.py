"""Paths and constants shared by every module.

Paths are built from this file's location, so the project works no matter which
folder PyCharm or the terminal starts in.
"""

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"

# Where the trained model and its results are saved. The tests point this at a
# temporary folder so they never overwrite your trained model.
ARTIFACTS_DIR = Path(os.environ.get("PAYGUARD_ARTIFACTS_DIR", ROOT / "artifacts"))

RANDOM_SEED = 42

TRANSACTION_TYPES = ["PAYMENT", "TRANSFER", "CASH_OUT", "DEBIT", "CASH_IN"]
FRAUD_PRONE_TYPES = ["TRANSFER", "CASH_OUT"]

NUMERIC_COLUMNS = [
    "step",
    "amount",
    "oldbalanceOrg",
    "newbalanceOrig",
    "oldbalanceDest",
    "newbalanceDest",
]
# Columns every PaySim-format file must have (plus isFraud when training).
REQUIRED_COLUMNS = NUMERIC_COLUMNS + ["type", "nameOrig", "nameDest"]
LABEL_COLUMN = "isFraud"

# Chronological split: the oldest 60% trains, the next 20% tunes, the newest 20% tests.
TRAIN_FRACTION = 0.60
VALIDATION_FRACTION = 0.20

# With fewer frauds than this in the test period, the results swing a lot by chance.
FEW_TEST_FRAUDS = 100

# Risk score bands (0-100). A score of 50 always means "at the review threshold"
# and 80 always means "at the hold threshold". See payguard/scoring.py.
WATCH_SCORE = 25
REVIEW_SCORE = 50
HOLD_SCORE = 80
BANDS = ["Low", "Watch", "Review", "Hold"]
BAND_ACTIONS = {
    "Low": "No action needed.",
    "Watch": "Below the review threshold. Keep it on record; no analyst time needed.",
    "Review": "Send to an analyst before the money leaves the recipient's account.",
    "Hold": "Hold the payment until an analyst has checked it.",
}

SYNTHETIC_DATA_NOTICE = (
    "All transactions are synthetic. PaySim is a simulator, not bank data, and the "
    "built-in generator is a smaller PaySim-style simulation. Results here do not "
    "show how the model would perform on real payments."
)
