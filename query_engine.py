import os
import sqlite3
import json
import time
import requests
from typing import Dict, Any, Tuple, List

from dotenv import load_dotenv

# Load environment variables from .env file
load_dotenv()

MODEL_NAME = "gemini-2.5-flash-lite"

# Retry configuration for rate-limit resilience
MAX_RETRIES = 3
BACKOFF_BASE = 1.5  # seconds


class QueryEngine:
    def __init__(self, db_path: str = "support_tickets.db", api_key: str = None):
        self.db_path = db_path
        self.api_key = api_key or os.environ.get("GEMINI_API_KEY", "")
        if not self.api_key:
            raise ValueError(
                "GEMINI_API_KEY not found. Set it in the .env file or "
                "pass it via the api_key parameter."
            )

    def _call_gemini(self, prompt: str, json_mode: bool = False) -> str:
        """Call the Gemini API with automatic retry + exponential backoff on 429."""
        headers = {'Content-Type': 'application/json'}
        payload = {
            "contents": [{"parts": [{"text": prompt}]}]
        }
        if json_mode:
            payload["generationConfig"] = {"responseMimeType": "application/json"}

        url = f"https://generativelanguage.googleapis.com/v1beta/models/{MODEL_NAME}:generateContent?key={self.api_key}"

        last_error = None
        for attempt in range(MAX_RETRIES):
            try:
                response = requests.post(url, headers=headers, json=payload, timeout=30)

                if response.status_code == 200:
                    result = response.json()
                    candidates = result.get('candidates', [])
                    if not candidates:
                        feedback = result.get('promptFeedback', {})
                        if feedback:
                            raise RuntimeError(f"Gemini blocked the request: {feedback}")
                        raise RuntimeError("No candidates returned from Gemini API.")
                    return candidates[0]['content']['parts'][0]['text']

                if response.status_code == 429:
                    wait = BACKOFF_BASE * (2 ** attempt)
                    print(f"[Rate limit] 429 received, backing off {wait:.1f}s (attempt {attempt + 1}/{MAX_RETRIES})")
                    time.sleep(wait)
                    last_error = "Rate limit exceeded (429)"
                    continue

                raise RuntimeError(f"Gemini API returned status {response.status_code}: {response.text}")

            except requests.exceptions.Timeout:
                last_error = "Request timed out"
                print(f"[Timeout] attempt {attempt + 1}/{MAX_RETRIES}")
                time.sleep(BACKOFF_BASE)
                continue
            except RuntimeError:
                raise
            except Exception as e:
                raise RuntimeError(f"Failed to connect to Gemini API: {e}")

        raise RuntimeError(f"Gemini API unavailable after {MAX_RETRIES} retries: {last_error}")

    def _execute_sql(self, sql_query: str) -> Tuple[List[Dict[str, Any]], List[str], str]:
        """Execute a SQL query on the SQLite database.

        Returns (rows, column_names, error_message).
        """
        conn = None
        try:
            conn = sqlite3.connect(self.db_path)
            conn.row_factory = sqlite3.Row
            cursor = conn.cursor()
            cursor.execute(sql_query)

            if cursor.description:
                columns = [col[0] for col in cursor.description]
                rows = [dict(row) for row in cursor.fetchall()]
                return rows, columns, ""
            else:
                conn.commit()
                return [], [], ""
        except sqlite3.Error as e:
            return [], [], str(e)
        finally:
            if conn:
                conn.close()

    def generate_sql(self, question: str, previous_error: str = None, previous_sql: str = None) -> Tuple[str, str]:
        """Translate a natural-language question into a SQLite SELECT query."""
        schema_info = """
        Table name: tickets
        Columns & Types:
        - ticket_id TEXT PRIMARY KEY (e.g. 'TKT-001')
        - created_at TEXT NOT NULL (datetime 'YYYY-MM-DD HH:MM:SS')
        - category TEXT NOT NULL (values: 'General', 'Billing', 'Technical')
        - priority TEXT NOT NULL (values: 'Low', 'Medium', 'High', 'Critical')
        - status TEXT NOT NULL (values: 'Open', 'Resolved', 'Escalated')
        - response_time_hrs REAL NOT NULL (hours to first response)
        - resolution_time_hrs REAL (hours to resolution, NULL if unresolved)
        - agent_id TEXT NOT NULL (e.g. 'AGT-01')
        - customer_rating INTEGER (1-5, NULL if unresolved)
        - issue_summary TEXT NOT NULL (free text)
        """

        time_rules = """
        IMPORTANT TIMING RULES:
        - The dataset spans January 2024 to April 2024.
        - NEVER use datetime('now') or date('now') — the current date is 2026 and would return 0 results.
        - For "this month" or "latest month", find the month of the latest ticket:
          strftime('%Y-%m', created_at) = (SELECT strftime('%Y-%m', MAX(created_at)) FROM tickets)
        - For "this week" or "latest week", query the latest week in the dataset.
        - "unresolved" means: status IN ('Open', 'Escalated')
        - "resolved" means: status = 'Resolved'
        """

        prompt = f"""You are a senior SQLite database administrator. Translate the user's question into a single valid SQLite SELECT query.

{schema_info}
{time_rules}

Rules:
1. Output valid JSON with exactly two keys: "sql" and "explanation".
2. "sql" must be a single SQLite SELECT statement string (no markdown).
3. Only generate SELECT queries — never INSERT, UPDATE, DELETE, DROP.
4. Protect against division by zero where relevant.

User Question: {question}
"""
        if previous_error:
            prompt += f"""
Note: A previous attempt generated this SQL:
{previous_sql}
But it failed with: {previous_error}
Please correct the SQL to fix this error.
"""
        prompt += "\nResponse format: JSON object with keys 'sql' and 'explanation'."

        raw_response = self._call_gemini(prompt, json_mode=True)

        try:
            parsed = json.loads(raw_response)
            sql = parsed.get("sql", "").strip()
            explanation = parsed.get("explanation", "").strip()

            # Strip accidental markdown fences
            for prefix in ("```sql", "```"):
                if sql.startswith(prefix):
                    sql = sql[len(prefix):]
            if sql.endswith("```"):
                sql = sql[:-3]
            sql = sql.strip()
        except Exception:
            # Fallback: try to extract SQL from raw text
            import re
            match = re.search(r'(SELECT[\s\S]+?)(?:;|$)', raw_response, re.IGNORECASE)
            if match:
                sql = match.group(1).strip()
                explanation = "Extracted fallback SQL query."
            else:
                raise ValueError(f"Failed to parse LLM response as SQL: {raw_response}")

        # Security: only allow SELECT / WITH statements
        sql_lower = sql.lower().lstrip()
        if not sql_lower.startswith("select") and not sql_lower.startswith("with"):
            raise ValueError("Generated query is not a SELECT statement.")

        return sql, explanation

    def synthesize_answer(self, question: str, sql_query: str, results: List[Dict[str, Any]]) -> str:
        """Synthesize a conversational answer from query results."""
        results_str = json.dumps(results, indent=2)

        prompt = f"""You are a professional customer support operations analyst.
A user asked: "{question}"

The system ran this SQL:
```sql
{sql_query}
```

Results (JSON):
```json
{results_str}
```

Provide a clear, concise natural-language answer based ONLY on these results.
Use bullet points or bold text where helpful. If results are empty, say no tickets matched.
Do not expose raw column names — use friendly terms (e.g. "Agent AGT-04" not "agent_id AGT-04").
Be factual — do not invent numbers."""

        return self._call_gemini(prompt, json_mode=False).strip()

    def query(self, question: str) -> Dict[str, Any]:
        """Main entry point: question → SQL → execute → synthesize answer.

        Includes automatic self-correction (up to 2 retries on SQL errors).
        """
        sql = ""
        error = ""
        rows: List[Dict[str, Any]] = []
        columns: List[str] = []

        for attempt in range(3):
            try:
                sql, _ = self.generate_sql(question, previous_error=error, previous_sql=sql)
                print(f"[Attempt {attempt + 1}] Generated SQL: {sql}")

                rows, columns, error = self._execute_sql(sql)
                if not error:
                    break
                print(f"[Attempt {attempt + 1}] SQL Execution Error: {error}")
            except Exception as e:
                error = str(e)
                print(f"[Attempt {attempt + 1}] SQL Generation Error: {error}")

        if error:
            return {
                "question": question,
                "sql": sql,
                "data": [],
                "columns": [],
                "answer": f"I was unable to answer due to an error: {error}",
                "error": error
            }

        try:
            answer = self.synthesize_answer(question, sql, rows)
        except Exception as e:
            print(f"Failed to synthesize answer: {e}")
            answer = f"Query executed successfully. Raw results: {rows}"

        return {
            "question": question,
            "sql": sql,
            "data": rows,
            "columns": columns,
            "answer": answer,
            "error": None
        }


if __name__ == '__main__':
    engine = QueryEngine(db_path="support_tickets.db")
    test_q = "How many critical tickets are unresolved?"
    print(f"Question: {test_q}")
    res = engine.query(test_q)
    print(f"\nAnswer: {res['answer']}")
    print(f"SQL: {res['sql']}")
    print(f"Data: {res['data']}")
