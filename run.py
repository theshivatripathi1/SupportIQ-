"""Application Launcher — starts FastAPI + Streamlit with one command.

Handles database bootstrapping, process management, and graceful shutdown.

Usage::

    python run.py
"""

import os
import subprocess
import sys
import time

_BASE_DIR = os.path.dirname(os.path.abspath(__file__))
_DB_PATH = os.path.join(_BASE_DIR, "support_tickets.db")


def _bootstrap_database() -> None:
    """Run ``ingest.py`` if the SQLite database does not exist yet."""
    if os.path.exists(_DB_PATH):
        print("[Boot] Database found - skipping ingestion.")
        return

    print("[Boot] Database not found - running ingestion...")
    subprocess.run([sys.executable, "ingest.py"], cwd=_BASE_DIR, check=True)
    print("[Boot] Ingestion complete.")


def _start_api() -> subprocess.Popen:
    """Launch the FastAPI backend via uvicorn."""
    cmd = [
        sys.executable, "-m", "uvicorn", "app.main:app",
        "--host", "127.0.0.1",
        "--port", "8000",
        "--log-level", "info",
    ]
    return subprocess.Popen(cmd, cwd=_BASE_DIR)


def _start_ui() -> subprocess.Popen:
    """Launch the Streamlit frontend."""
    cmd = [
        sys.executable, "-m", "streamlit", "run", "app/ui.py",
        "--server.port", "8501",
        "--server.address", "127.0.0.1",
        "--browser.gatherUsageStats", "false",
    ]
    return subprocess.Popen(cmd, cwd=_BASE_DIR)


def _terminate(proc: subprocess.Popen, label: str) -> None:
    """Gracefully stop a subprocess, falling back to kill."""
    try:
        print(f"[Shutdown] Stopping {label}...")
        proc.terminate()
        proc.wait(timeout=3)
    except Exception:
        proc.kill()


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def run() -> None:
    """Bootstrap the database and launch both services."""
    print("=" * 56)
    print("  DOTMappers · Support Intelligence Platform")
    print("=" * 56)

    _bootstrap_database()

    print("\n[Boot] Starting FastAPI  →  http://127.0.0.1:8000")
    api = _start_api()
    time.sleep(2)

    print("[Boot] Starting Streamlit →  http://127.0.0.1:8501\n")
    ui = _start_ui()

    print("[System] Both services running. Press Ctrl+C to stop.\n")

    try:
        while True:
            if api.poll() is not None:
                print(f"[System] FastAPI exited (code {api.returncode}).")
                break
            if ui.poll() is not None:
                print(f"[System] Streamlit exited (code {ui.returncode}).")
                break
            time.sleep(1)
    except KeyboardInterrupt:
        print("\n[System] Shutdown requested...")
    finally:
        _terminate(ui, "Streamlit")
        _terminate(api, "FastAPI")
        print("[System] Done. Goodbye!")


if __name__ == "__main__":
    run()
