"""Anomaly Detector — Heuristic & Statistical Ticket Anomaly Detection.

Flags operational anomalies in customer-support ticket data using a
two-layer approach:

1. **Heuristic rules** — SLA breaches, stale high-priority tickets,
   extreme response times, and satisfaction mismatches.
2. **Statistical outliers** — IQR-based resolution-time outliers and
   Z-score-based response-time outliers, computed per category.

Usage::

    python anomaly_detector.py
"""

import sqlite3
from typing import Any, Dict, List

import numpy as np
import pandas as pd


# ---------------------------------------------------------------------------
# Severity constants
# ---------------------------------------------------------------------------
_SEVERITY_ORDER: Dict[str, int] = {"High": 0, "Medium": 1, "Low": 2}


class AnomalyDetector:
    """Detect anomalies in the ``tickets`` table.

    Parameters
    ----------
    db_path : str
        Path to the SQLite database containing the ``tickets`` table.
    """

    def __init__(self, db_path: str = "support_tickets.db") -> None:
        self.db_path = db_path

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------
    def _get_data(self) -> pd.DataFrame:
        """Load all tickets from the database and coerce column types."""
        conn = sqlite3.connect(self.db_path)
        df = pd.read_sql_query("SELECT * FROM tickets", conn)
        conn.close()

        df["created_at"] = pd.to_datetime(df["created_at"])
        for col in ("response_time_hrs", "resolution_time_hrs", "customer_rating"):
            df[col] = pd.to_numeric(df[col], errors="coerce")
        return df

    @staticmethod
    def _make_record(row: pd.Series, value: str, anomaly_type: str,
                     reason: str, severity: str) -> Dict[str, Any]:
        """Build a standardised anomaly dict from a ticket row."""
        return {
            "ticket_id": row["ticket_id"],
            "created_at": row["created_at"].strftime("%Y-%m-%d %H:%M:%S"),
            "category": row["category"],
            "priority": row["priority"],
            "status": row["status"],
            "agent_id": row["agent_id"],
            "value": value,
            "anomaly_type": anomaly_type,
            "reason": reason,
            "severity": severity,
        }

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------
    def detect_anomalies(self) -> List[Dict[str, Any]]:
        """Run all heuristic and statistical checks.

        Returns
        -------
        list[dict]
            A list of anomaly records sorted by severity (High → Low)
            then by creation date.
        """
        df = self._get_data()
        if df.empty:
            return []

        anomalies: List[Dict[str, Any]] = []

        # Reference date = latest ticket in the dataset (avoids comparing
        # 2024-era data against the current wallclock in 2026).
        ref_date = df["created_at"].max()

        # ── Heuristic rules ───────────────────────────────────────────
        self._rule_stale_unresolved(df, anomalies, ref_date)
        self._rule_critical_sla_breach(df, anomalies)
        self._rule_extreme_response_time(df, anomalies)
        self._rule_satisfaction_mismatch(df, anomalies)

        # ── Statistical outliers ──────────────────────────────────────
        self._stat_resolution_outliers(df, anomalies)
        self._stat_response_outliers(df, anomalies)

        # Sort: High → Medium → Low, then chronologically
        anomalies.sort(
            key=lambda a: (_SEVERITY_ORDER.get(a["severity"], 3), a["created_at"])
        )
        return anomalies

    # ------------------------------------------------------------------
    # Heuristic rules
    # ------------------------------------------------------------------
    def _rule_stale_unresolved(self, df: pd.DataFrame,
                               out: list, ref_date) -> None:
        """Rule 1: High/Critical tickets unresolved for > 24 hours."""
        unresolved = df[df["status"].isin(["Open", "Escalated"])]
        for _, row in unresolved.iterrows():
            age = (ref_date - row["created_at"]).total_seconds() / 3600.0
            if row["priority"] in ("High", "Critical") and age > 24:
                out.append(self._make_record(
                    row,
                    value=f"Age: {age:.1f} hrs",
                    anomaly_type="Heuristic",
                    reason=(f"Unresolved {row['priority']} ticket is "
                            f"{age:.1f} hours old (> 24 h threshold)."),
                    severity="High" if row["priority"] == "Critical" else "Medium",
                ))

    def _rule_critical_sla_breach(self, df: pd.DataFrame, out: list) -> None:
        """Rule 2: Resolved Critical tickets that took > 12 h to close."""
        mask = (df["status"] == "Resolved") & (df["priority"] == "Critical")
        for _, row in df[mask].iterrows():
            if row["resolution_time_hrs"] > 12.0:
                out.append(self._make_record(
                    row,
                    value=f"Resolution: {row['resolution_time_hrs']:.1f} hrs",
                    anomaly_type="Heuristic",
                    reason=(f"Critical ticket resolved in "
                            f"{row['resolution_time_hrs']:.1f} h (SLA = 12 h)."),
                    severity="High",
                ))

    def _rule_extreme_response_time(self, df: pd.DataFrame, out: list) -> None:
        """Rule 3: First-response time > 24 hours."""
        for _, row in df[df["response_time_hrs"] > 24.0].iterrows():
            out.append(self._make_record(
                row,
                value=f"Response: {row['response_time_hrs']:.1f} hrs",
                anomaly_type="Heuristic",
                reason=(f"First response took {row['response_time_hrs']:.1f} h "
                        f"(> 24 h threshold)."),
                severity="High" if row["priority"] in ("Critical", "High") else "Medium",
            ))

    def _rule_satisfaction_mismatch(self, df: pd.DataFrame, out: list) -> None:
        """Rule 4: Low rating (1–2) despite very fast resolution (< 2 h)."""
        mask = (
            (df["status"] == "Resolved")
            & (df["resolution_time_hrs"] < 2.0)
            & (df["customer_rating"].isin([1, 2]))
        )
        for _, row in df[mask].iterrows():
            out.append(self._make_record(
                row,
                value=(f"Rating: {int(row['customer_rating'])}, "
                       f"Resolution: {row['resolution_time_hrs']:.1f} hrs"),
                anomaly_type="Heuristic",
                reason=(f"Low CSAT ({int(row['customer_rating'])}) despite "
                        f"fast resolution ({row['resolution_time_hrs']:.1f} h) "
                        f"— possible poor-quality fix."),
                severity="Medium",
            ))

    # ------------------------------------------------------------------
    # Statistical outliers
    # ------------------------------------------------------------------
    def _stat_resolution_outliers(self, df: pd.DataFrame, out: list) -> None:
        """IQR-based resolution-time outliers per category."""
        for cat in df["category"].unique():
            subset = df[
                (df["category"] == cat)
                & (df["status"] == "Resolved")
                & df["resolution_time_hrs"].notnull()
            ]
            if len(subset) < 5:
                continue

            q1 = subset["resolution_time_hrs"].quantile(0.25)
            q3 = subset["resolution_time_hrs"].quantile(0.75)
            upper = q3 + 1.5 * (q3 - q1)

            for _, row in subset[subset["resolution_time_hrs"] > upper].iterrows():
                # Skip if already flagged by Rule 2
                if any(
                    a["ticket_id"] == row["ticket_id"]
                    and "resolution" in a["reason"].lower()
                    for a in out
                ):
                    continue
                out.append(self._make_record(
                    row,
                    value=(f"Resolution: {row['resolution_time_hrs']:.1f} hrs "
                           f"(Threshold: {upper:.1f} hrs)"),
                    anomaly_type="Statistical",
                    reason=(f"Resolution-time outlier in '{cat}' category — "
                            f"{row['resolution_time_hrs']:.1f} h vs IQR "
                            f"threshold {upper:.1f} h."),
                    severity="High" if row["priority"] in ("Critical", "High") else "Medium",
                ))

    def _stat_response_outliers(self, df: pd.DataFrame, out: list) -> None:
        """IQR + Z-score response-time outliers per category."""
        for cat in df["category"].unique():
            subset = df[df["category"] == cat]
            if len(subset) < 5:
                continue

            q1 = subset["response_time_hrs"].quantile(0.25)
            q3 = subset["response_time_hrs"].quantile(0.75)
            upper = q3 + 1.5 * (q3 - q1)

            mean_v = subset["response_time_hrs"].mean()
            std_v = subset["response_time_hrs"].std()

            for _, row in subset[subset["response_time_hrs"] > upper].iterrows():
                if any(
                    a["ticket_id"] == row["ticket_id"]
                    and "response" in a["reason"].lower()
                    for a in out
                ):
                    continue

                z = ((row["response_time_hrs"] - mean_v) / std_v
                     if std_v > 0 else 0)
                if z > 2.0:
                    out.append(self._make_record(
                        row,
                        value=(f"Response: {row['response_time_hrs']:.1f} hrs "
                               f"(Threshold: {upper:.1f} hrs)"),
                        anomaly_type="Statistical",
                        reason=(f"Response-time outlier in '{cat}' — "
                                f"{row['response_time_hrs']:.1f} h "
                                f"(Z-score: {z:.2f})."),
                        severity=("Medium" if row["priority"] in ("Critical", "High")
                                  else "Low"),
                    ))


# ---------------------------------------------------------------------------
# CLI entry-point
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    detector = AnomalyDetector("support_tickets.db")
    results = detector.detect_anomalies()

    print(f"Detected {len(results)} anomalies.\n")
    for a in results[:5]:
        print(f"  [{a['severity']}] {a['ticket_id']} "
              f"({a['category']}/{a['priority']}): {a['reason']}")
