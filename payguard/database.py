"""A small SQL database of the payments, which can only be read.

The agent uses it to count, add up and rank payments. You can query it yourself too:

    python -m payguard.database "SELECT band, COUNT(*) FROM scores GROUP BY band"

Three things keep it safe, because the SQL is written by a language model:
* the file is opened read-only,
* SQLite refuses everything except reading (no INSERT, DROP, ATTACH, PRAGMA ...),
* a query that runs too long is stopped, and only the first rows come back.

The fraud labels are left out on purpose. A real analyst would not have them, and an agent
that could read them would not be investigating anything.
"""

from __future__ import annotations

import os
import sqlite3
import sys
import threading
import time
from contextlib import closing
from pathlib import Path

import pandas as pd

from payguard.config import ARTIFACTS_DIR
from payguard.scoring import ModelBundle, load_bundle

DATABASE = ARTIFACTS_DIR / "payguard.db"
MAX_ROWS = 50
MAX_SECONDS = 3.0

SCHEMA = """\
payments: every payment in the data
  transaction_id TEXT, day INTEGER, hour INTEGER (0-23),
  type TEXT (PAYMENT, TRANSFER, CASH_OUT, DEBIT, CASH_IN), amount REAL,
  sender TEXT, recipient TEXT,
  sender_balance_before REAL, sender_balance_after REAL,
  recipient_balance_before REAL, recipient_balance_after REAL
scores: only the payments of the test period, which are the ones that have a risk score
  transaction_id TEXT, risk_score REAL (0-100), band TEXT (Low, Watch, Review, Hold)
Join them on transaction_id. A payment is "flagged" when risk_score >= 50."""

_ALLOWED = {
    sqlite3.SQLITE_SELECT,
    sqlite3.SQLITE_READ,
    sqlite3.SQLITE_FUNCTION,
    sqlite3.SQLITE_RECURSIVE,
}
_build_lock = threading.Lock()


def build_database(bundle: ModelBundle, path: Path = DATABASE) -> Path:
    """Create the database, or keep the one that already matches this training run."""
    path = Path(path)
    version = str(bundle.metadata["created"])
    with _build_lock:
        if _version(path) == version:
            return path
        history, scored = bundle.history, bundle.scored
        payments = pd.DataFrame({
            "transaction_id": history["transaction_id"],
            "day": (history["step"] - 1) // 24 + 1,
            "hour": (history["step"] - 1) % 24,
            "type": history["type"].astype(str),
            "amount": history["amount"].round(2),
            "sender": history["nameOrig"],
            "recipient": history["nameDest"],
            "sender_balance_before": history["oldbalanceOrg"].round(2),
            "sender_balance_after": history["newbalanceOrig"].round(2),
            "recipient_balance_before": history["oldbalanceDest"].round(2),
            "recipient_balance_after": history["newbalanceDest"].round(2),
        })
        scores = scored[["transaction_id", "risk_score", "band"]]

        # Written next to the old file and swapped in at the end, so a half-built database
        # is never read.
        fresh = path.with_suffix(".building")
        fresh.unlink(missing_ok=True)
        with closing(sqlite3.connect(fresh)) as connection, connection:
            payments.to_sql("payments", connection, index=False)
            scores.to_sql("scores", connection, index=False)
            for table, column in (("payments", "transaction_id"), ("payments", "sender"),
                                  ("payments", "recipient"), ("scores", "transaction_id")):
                connection.execute(f"CREATE INDEX {table}_{column} ON {table} ({column})")
            connection.execute("CREATE TABLE about (version TEXT)")
            connection.execute("INSERT INTO about VALUES (?)", (version,))
        os.replace(fresh, path)
    return path


def _version(path: Path) -> str | None:
    if not path.exists():
        return None
    try:
        with closing(sqlite3.connect(path)) as connection:
            return connection.execute("SELECT version FROM about").fetchone()[0]
    except (sqlite3.Error, TypeError):
        return None


def run_query(sql: str, path: Path = DATABASE, max_rows: int = MAX_ROWS,
              max_seconds: float = MAX_SECONDS) -> dict:
    """Run one SELECT. Mistakes come back as text, so the agent can read and correct them."""
    def only_reading(action, *_):
        return sqlite3.SQLITE_OK if action in _ALLOWED else sqlite3.SQLITE_DENY

    deadline = time.monotonic() + max_seconds
    address = Path(path).resolve().as_uri() + "?mode=ro"
    try:
        with closing(sqlite3.connect(address, uri=True)) as connection:
            connection.set_authorizer(only_reading)
            connection.setlimit(sqlite3.SQLITE_LIMIT_LENGTH, 1_000_000)  # longest value
            connection.set_progress_handler(lambda: time.monotonic() > deadline, 10_000)
            cursor = connection.execute(sql)
            if cursor.description is None:
                return {"error": "Only SELECT queries are allowed."}
            columns = [column[0] for column in cursor.description]
            rows = cursor.fetchmany(max_rows + 1)
    except (sqlite3.Error, sqlite3.Warning) as error:
        message = str(error)
        if "not authorized" in message or "prohibited" in message:
            message = "Only reading is allowed: use a single SELECT query on payments and scores."
        elif "interrupted" in message:
            message = f"The query took longer than {max_seconds:g} seconds. Make it simpler."
        return {"error": message}
    result = {
        "columns": columns,
        "rows": [[round(v, 2) if isinstance(v, float) else v for v in row]
                 for row in rows[:max_rows]],
    }
    if len(rows) > max_rows:
        result["note"] = f"Only the first {max_rows} rows are shown."
    return result


def main() -> int:
    if len(sys.argv) != 2:
        print(f'Use: python -m payguard.database "SELECT ..."\n\nTables:\n{SCHEMA}')
        return 1
    result = run_query(sys.argv[1], build_database(load_bundle()))
    if "error" in result:
        print(result["error"])
        return 1
    print(pd.DataFrame(result["rows"], columns=result["columns"]).to_string(index=False))
    print(result.get("note", ""))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
