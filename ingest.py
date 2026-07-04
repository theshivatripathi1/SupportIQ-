"""Data Ingestion Pipeline — CSV to SQLite.

Reads ``support_tickets.csv``, normalises data types and timestamps,
then writes all records into a ``tickets`` table in an SQLite database.

Usage::

    python ingest.py
"""

import os
import sqlite3

import pandas as pd


# ---------------------------------------------------------------------------
# Schema definition (single source of truth)
# ---------------------------------------------------------------------------
CREATE_TABLE_SQL = """\
CREATE TABLE tickets (
    ticket_id           TEXT PRIMARY KEY,
    created_at          TEXT NOT NULL,
    category            TEXT NOT NULL,
    priority            TEXT NOT NULL,
    status              TEXT NOT NULL,
    response_time_hrs   REAL NOT NULL,
    resolution_time_hrs REAL,
    agent_id            TEXT NOT NULL,
    customer_rating     INTEGER,
    issue_summary       TEXT NOT NULL
);
"""

INSERT_SQL = """\
INSERT INTO tickets (
    ticket_id, created_at, category, priority, status,
    response_time_hrs, resolution_time_hrs, agent_id,
    customer_rating, issue_summary
) VALUES (
    :ticket_id, :created_at, :category, :priority, :status,
    :response_time_hrs, :resolution_time_hrs, :agent_id,
    :customer_rating, :issue_summary
);
"""


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------
def ingest_data(
    csv_path: str = "support_tickets.csv",
    db_path: str = "support_tickets.db",
) -> int:
    """Ingest a CSV of support tickets into an SQLite database.

    Parameters
    ----------
    csv_path : str
        Path to the source CSV file.
    db_path : str
        Path to the destination SQLite database (created if absent).

    Returns
    -------
    int
        Number of records ingested.

    Raises
    ------
    FileNotFoundError
        If *csv_path* does not exist.
    """
    print(f"[Ingest] Reading {csv_path} ...")

    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"Source CSV not found: {csv_path}")

    # ── Read & normalise ──────────────────────────────────────────────────
    df = pd.read_csv(csv_path)
    df.columns = [c.strip() for c in df.columns]

    df["created_at"] = pd.to_datetime(df["created_at"]).dt.strftime(
        "%Y-%m-%d %H:%M:%S"
    )
    for col in ("response_time_hrs", "resolution_time_hrs", "customer_rating"):
        df[col] = pd.to_numeric(df[col], errors="coerce")

    # ── Write to SQLite ───────────────────────────────────────────────────
    conn = sqlite3.connect(db_path)
    cur = conn.cursor()

    cur.execute("DROP TABLE IF EXISTS tickets")
    cur.execute(CREATE_TABLE_SQL)

    records = df.replace({pd.NA: None, float("nan"): None}).to_dict(
        orient="records"
    )
    cur.executemany(INSERT_SQL, records)
    conn.commit()

    cur.execute("SELECT COUNT(*) FROM tickets")
    count: int = cur.fetchone()[0]
    conn.close()

    print(f"[Ingest] Done: {count} tickets written to '{db_path}'.")
    return count


# ---------------------------------------------------------------------------
# CLI entry-point
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    _base = os.path.dirname(os.path.abspath(__file__))
    ingest_data(
        csv_path=os.path.join(_base, "support_tickets.csv"),
        db_path=os.path.join(_base, "support_tickets.db"),
    )
