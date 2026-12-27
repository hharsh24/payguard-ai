"""Shared test setup. Tests train a small model in a temporary folder, so your own trained
model in artifacts/ is never touched."""

import os
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
# This must be set before payguard.config is imported.
_folder = tempfile.TemporaryDirectory(prefix="payguard-tests-", ignore_cleanup_errors=True)
os.environ["PAYGUARD_ARTIFACTS_DIR"] = _folder.name
# The tests never use your real Gemini key.
os.environ["PAYGUARD_ENV_FILE"] = os.path.join(_folder.name, "no.env")
os.environ.pop("GEMINI_API_KEY", None)

import pytest  # noqa: E402

from payguard.data import generate_transactions  # noqa: E402
from payguard.scoring import load_bundle  # noqa: E402
from payguard.training import train_and_save  # noqa: E402


@pytest.fixture(scope="session")
def transactions():
    return generate_transactions(30_000, seed=1)


@pytest.fixture(scope="session")
def bundle(transactions):
    source = {"kind": "simulated", "name": "Test data", "rows": len(transactions), "notes": []}
    train_and_save(transactions, source, seed=1)
    return load_bundle()


@pytest.fixture(scope="session")
def top_alert(bundle):
    return bundle.scored.sort_values("risk_score", ascending=False).iloc[0]
