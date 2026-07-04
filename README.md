
# SupportIQ - AI-Powered Support Intelligence Platform

> AI-powered customer support analytics built for the **DOTMappers IT Pvt. Ltd.** AI Engineer Assessment.

Ingests 500 support tickets from CSV, stores them in SQLite, answers natural-language questions via Gemini LLM, and flags operational anomalies — all exposed through a FastAPI REST API and a Streamlit dashboard.

---

## Architecture

```
┌──────────────────┐      ┌──────────────────────┐
│  support_tickets │      │   Gemini 2.5 Flash   │
│      .csv        │      │        Lite           │
└────────┬─────────┘      └──────────┬────────────┘
         │ ingest.py                 │ NL → SQL / Synthesis
         ▼                           ▼
┌──────────────────┐      ┌──────────────────────┐
│    SQLite DB      │◄────│  QueryEngine         │
│ (support_tickets  │     │  (query_engine.py)    │
│      .db)         │     └──────────────────────┘
└────────┬─────────┘               ▲
         │                         │
         ├─────────────────────────┤
         │                         │
         ▼                         ▼
┌──────────────────┐      ┌──────────────────────┐
│ AnomalyDetector  │      │   FastAPI REST API    │
│ (Heuristic + IQR │      │   (app/main.py)       │
│  + Z-score)      │      │                       │
└──────────────────┘      └──────────┬────────────┘
                                     │ HTTP
                                     ▼
                          ┌──────────────────────┐
                          │  Streamlit Dashboard  │
                          │  (app/ui.py)          │
                          └──────────────────────┘
```

---

## Quick Start

### Prerequisites

- Python 3.9+
- A Gemini API key (a default free-tier key is pre-configured for evaluation)

### Setup

```bash
cd "AI Engineer Assessment"
pip install -r requirements.txt
```

3. Configure your API key (a default key is pre-configured in `.env` for evaluation):
```bash
# .env file (already included)
GEMINI_API_KEY=your_api_key_here
```

4. Run the application:
```bash
python run.py
```

This single command will:
1. Ingest `support_tickets.csv` → SQLite (if the DB doesn't exist yet)
2. Launch FastAPI backend at **http://127.0.0.1:8000**
3. Launch Streamlit frontend at **http://127.0.0.1:8501**

---

## Project Structure

```
├── ingest.py              # CSV → SQLite ingestion pipeline
├── query_engine.py        # NL → SQL translation via Gemini + self-correction
├── anomaly_detector.py    # Heuristic + statistical anomaly detection
├── run.py                 # Single-command launcher (FastAPI + Streamlit)
├── app/
│   ├── main.py            # FastAPI REST API (4 endpoints)
│   └── ui.py              # Streamlit dashboard
├── tests/
│   └── test_components.py # Unit tests (ingestion, anomalies, query engine)
├── support_tickets.csv    # Source dataset (500 rows)
├── requirements.txt       # Python dependencies
└── README.md
```

---

## Key Technical Decisions

| Decision | Rationale |
|---|---|
| **Gemini 2.5 Flash Lite** | Higher free-tier rate limits than the base Flash model, optimised for low-latency high-volume use |
| **SQLite** | Zero-config embedded DB — no infrastructure needed for the evaluator to run locally |
| **JSON mode** for SQL generation | `responseMimeType: "application/json"` ensures structured output from the LLM |
| **Exponential backoff** | Automatic retry (1.5s → 3s → 6s) on 429 rate limits — invisible to the user |
| **Self-correcting SQL** | If generated SQL fails execution, the error is fed back to the LLM for up to 2 retries |
| **IQR + Z-score** anomaly detection | IQR flags gross outliers; Z-score (> 2σ) confirms statistical significance per category |
| **Streamlit native components** | `st.metric`, `st.status`, `st.expander` — minimal CSS, maximum maintainability |

---

## API Documentation

Interactive Swagger docs: **http://127.0.0.1:8000/docs**

### `GET /health`

```json
{
  "status": "healthy",
  "database": "connected (500 records)",
  "llm": "configured",
  "model": "gemini-2.5-flash-lite"
}
```

### `POST /query`

```bash
curl -X POST http://127.0.0.1:8000/query \
  -H "Content-Type: application/json" \
  -d '{"query": "How many critical tickets are unresolved?"}'
```

```json
{
  "question": "How many critical tickets are unresolved?",
  "sql": "SELECT COUNT(*) FROM tickets WHERE priority = 'Critical' AND status != 'Resolved'",
  "data": [{"COUNT(*)": 31}],
  "columns": ["COUNT(*)"],
  "answer": "There are **31** unresolved critical tickets.",
  "error": null
}
```

### `GET /anomalies`

Returns all flagged anomalies with severity, type, and reason.

### `GET /tickets?page=1&limit=50&category=Billing&status=Open`

Paginated, filterable ticket listing.

---

## Running Tests

### Unit Tests

```bash
python -m unittest discover -s tests -v
```

Tests ingestion correctness, anomaly detection rules, SQL injection prevention, and self-correction retry logic.

### Integration Tests

```bash
python verify_system.py
```

Boots a temporary FastAPI server, validates all endpoints end-to-end with live LLM calls.

---

## Sample Queries

| Query | What it tests |
|---|---|
| "How many tickets are currently open?" | Basic count with status filter |
| "Which agent resolved the most tickets this month?" | Aggregation + temporal logic |
| "Show me all Critical tickets not resolved within 12 hours." | SLA filtering |
| "What is the average customer rating for Technical tickets?" | AVG with category filter |
| "Are there any anomalies in resolution times this week?" | Temporal + anomaly awareness |

---

## Known Limitations

- **Free-tier rate limits**: The default API key is subject to Gemini free-tier quotas. The system retries automatically, but sustained heavy use may still hit limits.
- **Historical data**: The dataset covers Jan–Apr 2024. Queries using "today" or "now" are intercepted in the prompt to avoid empty results.
- **SQLite**: Not suitable for concurrent production workloads — appropriate for this assessment scope.

---

## What I Would Improve With More Time

1. **Vector search** over `issue_summary` for semantic ticket similarity
2. **Streaming responses** via SSE for real-time LLM output
3. **PostgreSQL** with connection pooling for production scale
4. **Role-based access control** on the API
5. **CI/CD pipeline** with automated test runs on every push
