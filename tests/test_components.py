"""Unit Tests — Ingestion, Anomaly Detection, and Query Engine.

Run all tests::

    python -m unittest discover -s tests -v
"""

import os
import sqlite3
import sys
import tempfile
import unittest
from unittest.mock import MagicMock, patch

# Ensure project root is importable
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from anomaly_detector import AnomalyDetector
from ingest import ingest_data
from query_engine import QueryEngine


# ═══════════════════════════════════════════════════════════════════════════
# Ingestion Tests
# ═══════════════════════════════════════════════════════════════════════════
class TestIngestion(unittest.TestCase):
    """Verify CSV → SQLite ingestion with type coercion and NULL handling."""

    def setUp(self):
        self.csv_file = tempfile.NamedTemporaryFile(
            mode="w", delete=False, suffix=".csv"
        )
        self.db_file = tempfile.NamedTemporaryFile(delete=False, suffix=".db")
        self.db_file.close()

        self.csv_file.write(
            "ticket_id,created_at,category,priority,status,"
            "response_time_hrs,resolution_time_hrs,agent_id,"
            "customer_rating,issue_summary\n"
            "TKT-001,2024-01-01 10:00,Billing,High,Resolved,"
            "1.5,5.0,AGT-01,5,Invoice issue\n"
            "TKT-002,2024-01-02 12:00,Technical,Critical,Open,"
            "2.0,,AGT-02,,System down\n"
        )
        self.csv_file.close()

    def tearDown(self):
        os.unlink(self.csv_file.name)
        os.unlink(self.db_file.name)

    def test_ingest_data(self):
        count = ingest_data(self.csv_file.name, self.db_file.name)
        self.assertEqual(count, 2)

        conn = sqlite3.connect(self.db_file.name)
        rows = conn.execute(
            "SELECT * FROM tickets ORDER BY ticket_id"
        ).fetchall()
        conn.close()

        self.assertEqual(len(rows), 2)

        # Row 1 — fully populated
        self.assertEqual(rows[0][0], "TKT-001")
        self.assertEqual(rows[0][1], "2024-01-01 10:00:00")
        self.assertEqual(rows[0][2], "Billing")
        self.assertEqual(rows[0][3], "High")
        self.assertEqual(rows[0][4], "Resolved")
        self.assertEqual(rows[0][5], 1.5)
        self.assertEqual(rows[0][6], 5.0)
        self.assertEqual(rows[0][7], "AGT-01")
        self.assertEqual(rows[0][8], 5)
        self.assertEqual(rows[0][9], "Invoice issue")

        # Row 2 — NULLs for resolution_time_hrs and customer_rating
        self.assertEqual(rows[1][0], "TKT-002")
        self.assertIsNone(rows[1][6])
        self.assertIsNone(rows[1][8])


# ═══════════════════════════════════════════════════════════════════════════
# Anomaly Detector Tests
# ═══════════════════════════════════════════════════════════════════════════
class TestAnomalyDetector(unittest.TestCase):
    """Verify heuristic anomaly rules against a controlled ticket set."""

    def setUp(self):
        self.db_file = tempfile.NamedTemporaryFile(delete=False, suffix=".db")
        self.db_file.close()

        conn = sqlite3.connect(self.db_file.name)
        conn.execute("""\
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
            )
        """)

        # max date = 2024-01-10 12:00:00
        tickets = [
            ("TKT-OK",           "2024-01-10 10:00:00", "Billing",   "Medium",   "Resolved", 1.0,  2.0,  "AGT-01", 5,    "Normal query"),
            ("TKT-OLD-CRIT",     "2024-01-08 09:00:00", "Technical", "Critical", "Open",     2.0,  None, "AGT-02", None, "Critical unresolved"),
            ("TKT-SLA-BREACH",   "2024-01-09 10:00:00", "Technical", "Critical", "Resolved", 1.0,  15.0, "AGT-01", 4,    "SLA breach"),
            ("TKT-SATISFACTION", "2024-01-10 11:00:00", "General",   "Low",      "Resolved", 0.5,  0.5,  "AGT-03", 1,    "Quick but low rating"),
            ("TKT-LONG-RESP",    "2024-01-09 08:00:00", "Billing",   "Low",      "Open",     26.0, None, "AGT-01", None, "Very slow response"),
        ]
        conn.executemany("INSERT INTO tickets VALUES (?,?,?,?,?,?,?,?,?,?)", tickets)
        conn.commit()
        conn.close()

        self.detector = AnomalyDetector(self.db_file.name)

    def tearDown(self):
        os.unlink(self.db_file.name)

    def test_detect_heuristic_anomalies(self):
        anomalies = self.detector.detect_anomalies()
        self.assertEqual(len(anomalies), 4)

        ids = [a["ticket_id"] for a in anomalies]
        self.assertIn("TKT-OLD-CRIT", ids)
        self.assertIn("TKT-SLA-BREACH", ids)
        self.assertIn("TKT-SATISFACTION", ids)
        self.assertIn("TKT-LONG-RESP", ids)
        self.assertNotIn("TKT-OK", ids)


# ═══════════════════════════════════════════════════════════════════════════
# Query Engine Tests
# ═══════════════════════════════════════════════════════════════════════════
class TestQueryEngine(unittest.TestCase):
    """Verify SQL security checks and self-correction retry logic."""

    def setUp(self):
        self.engine = QueryEngine(db_path=":memory:", api_key="TEST_KEY")

    def test_security_check_non_select(self):
        self.engine._call_gemini = MagicMock(
            return_value='{"sql": "DROP TABLE tickets;", "explanation": "deleting"}'
        )
        with self.assertRaises(ValueError) as ctx:
            self.engine.generate_sql("Delete all tickets")
        self.assertIn("not a SELECT statement", str(ctx.exception))

    @patch("query_engine.sqlite3.connect")
    @patch("query_engine.requests.post")
    def test_query_self_correction(self, mock_post, mock_connect):
        # First call → bad SQL; second call → corrected SQL
        resp_bad = MagicMock(status_code=200)
        resp_bad.json.return_value = {
            "candidates": [{"content": {"parts": [{"text":
                '{"sql": "SELECT COUNT(*) FROM non_existent_table", '
                '"explanation": "bad"}'}]}}]
        }

        resp_ok = MagicMock(status_code=200)
        resp_ok.json.return_value = {
            "candidates": [{"content": {"parts": [{"text":
                '{"sql": "SELECT COUNT(*) FROM tickets", '
                '"explanation": "fixed"}'}]}}]
        }

        mock_post.side_effect = [resp_bad, resp_ok, resp_ok]

        mock_conn = MagicMock()
        mock_cur = MagicMock()
        mock_cur.execute.side_effect = [
            sqlite3.Error("no such table: non_existent_table"),
            MagicMock(),
        ]
        mock_cur.description = [("count",)]
        mock_cur.fetchall.return_value = [{"count": 100}]
        mock_conn.cursor.return_value = mock_cur
        mock_connect.return_value = mock_conn

        engine = QueryEngine(db_path="mock.db", api_key="TEST")
        result = engine.query("How many tickets exist?")

        self.assertEqual(result["sql"], "SELECT COUNT(*) FROM tickets")
        self.assertIsNone(result["error"])
        self.assertEqual(result["data"], [{"count": 100}])
        self.assertEqual(mock_cur.execute.call_count, 2)


if __name__ == "__main__":
    unittest.main()
