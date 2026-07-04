"""FastAPI REST API — Support Ticket Intelligence.

Exposes four endpoints:

* ``GET  /health``     — system health check (DB + LLM status).
* ``POST /query``      — natural-language query → SQL → answer.
* ``GET  /anomalies``  — heuristic & statistical anomaly report.
* ``GET  /tickets``    — paginated, filterable ticket listing.

Interactive docs available at ``/docs`` when the server is running.

Usage::

    uvicorn app.main:app --host 127.0.0.1 --port 8000
"""

import os
import sqlite3
import sys
from typing import Any, Dict, List, Optional

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

# Ensure the project root is importable
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from anomaly_detector import AnomalyDetector  # noqa: E402
from query_engine import MODEL_NAME, QueryEngine  # noqa: E402

# ---------------------------------------------------------------------------
# Application setup
# ---------------------------------------------------------------------------
app = FastAPI(
    title="DOTMappers Support Intelligence API",
    description="REST API for querying support tickets and detecting anomalies.",
    version="2.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ---------------------------------------------------------------------------
# Shared instances
# ---------------------------------------------------------------------------
_DB_PATH = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "support_tickets.db",
)
_query_engine = QueryEngine(db_path=_DB_PATH)
_anomaly_detector = AnomalyDetector(db_path=_DB_PATH)


# ---------------------------------------------------------------------------
# Pydantic models
# ---------------------------------------------------------------------------
class QueryRequest(BaseModel):
    query: str = Field(..., description="Natural-language question about ticket data.")


class QueryResponse(BaseModel):
    question: str
    sql: str
    data: List[Dict[str, Any]]
    columns: List[str]
    answer: str
    error: Optional[str] = None


class HealthResponse(BaseModel):
    status: str
    database: str
    llm: str
    model: str
    error: Optional[str] = None


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------
@app.get("/health", response_model=HealthResponse)
def health_check():
    """Lightweight liveness probe — checks DB connectivity and API-key presence."""
    # Database
    db_status = "unconnected"
    try:
        conn = sqlite3.connect(_DB_PATH)
        count = conn.execute("SELECT COUNT(*) FROM tickets").fetchone()[0]
        db_status = f"connected ({count} records)"
        conn.close()
    except Exception as exc:
        db_status = f"error: {exc}"

    # LLM key
    llm_status = "unconfigured"
    try:
        llm_status = "configured" if len(_query_engine.api_key) > 10 else "missing_api_key"
    except Exception as exc:
        llm_status = f"error: {exc}"

    overall = "healthy"
    if any(flag in db_status for flag in ("error",)) or llm_status != "configured":
        overall = "degraded"

    return {
        "status": overall,
        "database": db_status,
        "llm": llm_status,
        "model": MODEL_NAME,
    }


@app.post("/query", response_model=QueryResponse)
def ask_question(request: QueryRequest):
    """Translate a natural-language question into SQL, execute, and synthesise an answer."""
    if not request.query.strip():
        raise HTTPException(status_code=400, detail="Query cannot be empty.")

    try:
        return _query_engine.query(request.query)
    except Exception as exc:
        return {
            "question": request.query,
            "sql": "",
            "data": [],
            "columns": [],
            "answer": f"System error: {exc}",
            "error": str(exc),
        }


@app.get("/anomalies")
def get_anomalies():
    """Return all detected heuristic and statistical anomalies."""
    try:
        items = _anomaly_detector.detect_anomalies()
        return {"count": len(items), "anomalies": items}
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Anomaly detection error: {exc}")


@app.get("/tickets")
def get_tickets(
    page: int = Query(1, ge=1, description="Page number (1-indexed)."),
    limit: int = Query(50, ge=1, le=100, description="Results per page."),
    category: Optional[str] = Query(None, description="Filter by category."),
    status: Optional[str] = Query(None, description="Filter by status."),
    priority: Optional[str] = Query(None, description="Filter by priority."),
):
    """Return a paginated, optionally filtered list of tickets."""
    try:
        conn = sqlite3.connect(_DB_PATH)
        conn.row_factory = sqlite3.Row
        cur = conn.cursor()

        where = "WHERE 1=1"
        params: list = []

        if category:
            where += " AND category = ?"
            params.append(category)
        if status:
            where += " AND status = ?"
            params.append(status)
        if priority:
            where += " AND priority = ?"
            params.append(priority)

        # Total count
        total = cur.execute(
            f"SELECT COUNT(*) FROM tickets {where}", params
        ).fetchone()[0]

        # Paginated results
        offset = (page - 1) * limit
        rows = cur.execute(
            f"SELECT * FROM tickets {where} ORDER BY created_at DESC LIMIT ? OFFSET ?",
            params + [limit, offset],
        ).fetchall()

        conn.close()

        return {
            "total_records": total,
            "page": page,
            "limit": limit,
            "total_pages": (total + limit - 1) // limit,
            "tickets": [dict(r) for r in rows],
        }
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Error fetching tickets: {exc}")


# ---------------------------------------------------------------------------
# Standalone runner
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="127.0.0.1", port=8000)
