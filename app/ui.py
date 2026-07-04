"""DOTMappers Support Intelligence — Streamlit Dashboard.

A clean, professional SaaS-style UI built primarily with Streamlit's native
components, minimal custom CSS, and a consistent Plotly color palette.
"""

import streamlit as st
import pandas as pd
import numpy as np
import requests
import sqlite3
import json
import os
import plotly.express as px
import plotly.graph_objects as go
from datetime import datetime

# ---------------------------------------------------------------------------
# Page config
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="DOTMappers · Support Intelligence",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
API_BASE = os.environ.get("API_BASE_URL", "http://127.0.0.1:8000")
DB_PATH = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "support_tickets.db",
)

# Consistent color palette
COLORS = {
    "primary": "#2563eb",
    "critical": "#dc2626",
    "high": "#ea580c",
    "medium": "#d97706",
    "low": "#059669",
    "resolved": "#10b981",
    "open": "#3b82f6",
    "escalated": "#ef4444",
}
PRIORITY_COLORS = {"Low": COLORS["low"], "Medium": COLORS["medium"],
                   "High": COLORS["high"], "Critical": COLORS["critical"]}
STATUS_COLORS = {"Resolved": COLORS["resolved"], "Open": COLORS["open"],
                 "Escalated": COLORS["escalated"]}

# ---------------------------------------------------------------------------
# Minimal CSS — only typography and a few accent tweaks
# ---------------------------------------------------------------------------
st.markdown("""<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');
html, body, [class*="css"], .stMarkdown { font-family: 'Inter', sans-serif; }
h1, h2, h3 { letter-spacing: -0.02em; }
div.stButton > button[kind="primary"] {
    background: #2563eb; color: #fff; border: none;
    font-weight: 600; border-radius: 8px;
}
div.stButton > button[kind="primary"]:hover {
    background: #1d4ed8; color: #fff;
}
div[data-testid="stMetric"] label { font-size: 0.8rem; text-transform: uppercase;
    letter-spacing: 0.05em; color: #64748b; font-weight: 600; }
</style>""", unsafe_allow_html=True)

# ---------------------------------------------------------------------------
# Data helpers
# ---------------------------------------------------------------------------

def _db():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def load_tickets() -> pd.DataFrame:
    conn = _db()
    df = pd.read_sql_query("SELECT * FROM tickets", conn)
    conn.close()
    df["created_at"] = pd.to_datetime(df["created_at"])
    for c in ("response_time_hrs", "resolution_time_hrs", "customer_rating"):
        df[c] = pd.to_numeric(df[c], errors="coerce")
    return df


def api_query(prompt: str) -> dict:
    """Call the /query endpoint with a natural-language prompt."""
    try:
        r = requests.post(f"{API_BASE}/query",
                          json={"query": prompt}, timeout=60)
        if r.status_code == 200:
            return r.json()
        return {"answer": f"API error {r.status_code}", "error": str(r.status_code)}
    except Exception as e:
        return {"answer": f"Connection error: {e}", "error": str(e)}


def api_health() -> dict | None:
    try:
        r = requests.get(f"{API_BASE}/health", timeout=3)
        return r.json() if r.status_code == 200 else None
    except Exception:
        return None

# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------
st.sidebar.markdown("### 📊 DOTMappers IT")
st.sidebar.caption("Support Intelligence Console")
st.sidebar.divider()

page = st.sidebar.radio(
    "Navigation",
    ["Dashboard", "AI Query Assistant", "Anomaly Detector", "Ticket Explorer"],
    index=0,
)

st.sidebar.divider()

# SLA controls
st.sidebar.markdown("**SLA Thresholds**")
sla_critical = st.sidebar.slider("Critical (hrs)", 4, 48, 12)
sla_standard = st.sidebar.slider("Standard (hrs)", 8, 72, 24)

# Health indicator
st.sidebar.divider()
health = api_health()
if health and health.get("status") == "healthy":
    st.sidebar.success(f"API online · {health['database']}")
    st.sidebar.caption(f"Model: `{health.get('model', 'N/A')}`")
else:
    st.sidebar.warning("API offline — using local DB")


# ═══════════════════════════════════════════════════════════════════════════
# PAGE: Dashboard
# ═══════════════════════════════════════════════════════════════════════════
if page == "Dashboard":
    st.title("Support Operations Dashboard")
    st.caption("DOTMappers IT Pvt. Ltd. · Real-time SLA & Performance Analytics")

    try:
        df = load_tickets()
    except Exception as e:
        st.error(f"Could not load ticket data: {e}")
        st.stop()

    # ── SLA compliance ─────────────────────────────────────────────────────
    resolved = df[df["status"] == "Resolved"].copy()
    if not resolved.empty:
        resolved["sla_target"] = resolved["priority"].map(
            lambda p: sla_critical if p == "Critical" else sla_standard
        )
        resolved["sla_met"] = resolved["resolution_time_hrs"] <= resolved["sla_target"]
        sla_pct = resolved["sla_met"].mean() * 100
        sla_met_count = int(resolved["sla_met"].sum())
        sla_breach_count = len(resolved) - sla_met_count
    else:
        sla_pct, sla_met_count, sla_breach_count = 100.0, 0, 0

    total = len(df)
    unresolved = len(df[df["status"].isin(["Open", "Escalated"])])
    avg_response = df["response_time_hrs"].mean()
    avg_csat = df.loc[df["status"] == "Resolved", "customer_rating"].mean()

    # ── KPI row ────────────────────────────────────────────────────────────
    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric("Total Tickets", f"{total:,}")
    k2.metric("Unresolved", f"{unresolved:,}", delta=f"{unresolved/total*100:.0f}%",
              delta_color="inverse")
    k3.metric("SLA Compliance", f"{sla_pct:.1f}%",
              delta=f"{sla_breach_count} breaches", delta_color="inverse")
    k4.metric("Avg Response", f"{avg_response:.1f} hrs")
    k5.metric("Avg CSAT", f"{avg_csat:.2f} / 5")

    st.divider()

    # ── Charts row 1 ──────────────────────────────────────────────────────
    c1, c2 = st.columns(2)

    with c1:
        st.subheader("Tickets by Category & Priority")
        cat_pri = df.groupby(["category", "priority"]).size().reset_index(name="count")
        fig = px.bar(cat_pri, x="category", y="count", color="priority",
                     barmode="group", color_discrete_map=PRIORITY_COLORS,
                     template="plotly_white",
                     labels={"count": "Tickets", "category": "Category"})
        fig.update_layout(margin=dict(t=10, b=10), height=320,
                          paper_bgcolor="rgba(0,0,0,0)")
        st.plotly_chart(fig, use_container_width=True)

    with c2:
        st.subheader("Status Distribution")
        status_counts = df["status"].value_counts().reset_index()
        status_counts.columns = ["status", "count"]
        fig2 = px.pie(status_counts, values="count", names="status", hole=0.45,
                      color="status", color_discrete_map=STATUS_COLORS,
                      template="plotly_white")
        fig2.update_layout(margin=dict(t=10, b=10), height=320,
                           paper_bgcolor="rgba(0,0,0,0)")
        st.plotly_chart(fig2, use_container_width=True)

    # ── Charts row 2: SLA breaches + Agent leaderboard ────────────────────
    c3, c4 = st.columns(2)

    with c3:
        st.subheader("SLA Breaches by Category")
        if not resolved.empty:
            breached = resolved[~resolved["sla_met"]]
            if not breached.empty:
                br_cat = breached.groupby(["category", "priority"]).size().reset_index(name="count")
                fig3 = px.bar(br_cat, x="category", y="count", color="priority",
                              barmode="stack", color_discrete_map=PRIORITY_COLORS,
                              template="plotly_white",
                              labels={"count": "Breaches"})
                fig3.update_layout(margin=dict(t=10, b=10), height=320,
                                   paper_bgcolor="rgba(0,0,0,0)")
                st.plotly_chart(fig3, use_container_width=True)
            else:
                st.info("No SLA breaches under current thresholds.")

    with c4:
        st.subheader("Agent Leaderboard")
        ag = df.groupby("agent_id").agg(
            assigned=("ticket_id", "count"),
            resolved=("status", lambda x: (x == "Resolved").sum()),
            avg_csat=("customer_rating", "mean"),
        ).reset_index()
        ag["resolution_%"] = (ag["resolved"] / ag["assigned"] * 100).round(1)
        ag = ag.sort_values("avg_csat", ascending=False)
        ag.columns = ["Agent", "Assigned", "Resolved", "Avg CSAT", "Resolution %"]
        st.dataframe(
            ag.style.format({"Avg CSAT": "{:.2f}", "Resolution %": "{:.1f}%"}),
            use_container_width=True, hide_index=True, height=320,
        )

    # ── Staffing simulator (expander) ─────────────────────────────────────
    with st.expander("📅 Staffing & Backlog Simulator", expanded=False):
        sc1, sc2 = st.columns([1, 2])
        with sc1:
            incoming = st.slider("Incoming tickets / day", 5, 100, 25, 5)
            agents = st.slider("Staffed agents", 1, 20, 5)
            capacity = st.slider("Agent daily capacity", 2, 20, 6)
            daily_cap = agents * capacity
            net = incoming - daily_cap
            st.metric("Net daily change", f"{'+' if net > 0 else ''}{net}")
            run_audit = st.button("AI Staffing Audit", type="primary")

        with sc2:
            days = list(range(31))
            backlog = []
            val = unresolved
            for _ in days:
                backlog.append(val)
                val = max(0, val + net)
            fig_proj = go.Figure(go.Scatter(
                x=days, y=backlog, mode="lines+markers",
                line=dict(color=COLORS["critical"] if net > 0 else COLORS["primary"], width=2),
                marker=dict(size=4),
            ))
            fig_proj.update_layout(
                title="30-Day Backlog Projection",
                xaxis_title="Day", yaxis_title="Queue Size",
                template="plotly_white", height=280,
                margin=dict(t=35, b=10, l=10, r=10),
                paper_bgcolor="rgba(0,0,0,0)",
            )
            st.plotly_chart(fig_proj, use_container_width=True)

        if run_audit:
            prompt = f"""You are a management consultant. Current metrics:
- Unresolved backlog: {unresolved}
- Incoming: {incoming}/day, Agents: {agents}, Capacity: {capacity}/agent/day
- Net daily change: {net}
Provide a concise staffing recommendation: is the team sized correctly?
What is the optimal agent count? What risks exist over 30 days?"""
            with st.status("Generating staffing recommendation…", expanded=True):
                result = api_query(prompt)
                st.markdown(result.get("answer", "No response."))

    # ── Agent coach (expander) ────────────────────────────────────────────
    with st.expander("🏆 AI Agent Coach", expanded=False):
        agent_list = sorted(df["agent_id"].unique())
        sel_agent = st.selectbox("Select agent", agent_list, key="coach_agent")
        if st.button("Generate coaching plan", type="primary", key="coach_btn"):
            a = df[df["agent_id"] == sel_agent]
            a_resolved = a[a["status"] == "Resolved"]
            prompt = f"""You are a supportive operations manager. Agent {sel_agent}:
- Assigned: {len(a)}, Resolved: {len(a_resolved)}
- Avg CSAT: {a_resolved['customer_rating'].mean():.2f}/5
- Avg resolution time: {a_resolved['resolution_time_hrs'].mean():.1f} hrs
Write a brief, actionable coaching plan (3 bullet points max)."""
            with st.status("Generating coaching plan…", expanded=True):
                result = api_query(prompt)
                st.markdown(result.get("answer", "No response."))


# ═══════════════════════════════════════════════════════════════════════════
# PAGE: AI Query Assistant
# ═══════════════════════════════════════════════════════════════════════════
elif page == "AI Query Assistant":
    st.title("AI Query Assistant")
    st.caption("Ask natural-language questions — Gemini translates them to SQL and answers.")

    tab_query, tab_classify = st.tabs(["💬 Query Console", "🏷️ Ticket Classifier"])

    with tab_query:
        # Quick-action buttons
        st.markdown("**Quick actions**")
        qc1, qc2, qc3 = st.columns(3)
        preset = ""
        with qc1:
            if st.button("Open tickets count"):
                preset = "How many tickets are currently open?"
        with qc2:
            if st.button("Top agent this month"):
                preset = "Which agent resolved the most tickets this month?"
        with qc3:
            if st.button("Critical SLA breaches"):
                preset = "Show me all Critical tickets not resolved within 12 hours."

        query_text = st.text_input("Your question:", value=preset,
                                   placeholder="e.g. What is the average customer rating for Technical tickets?")

        if st.button("Run Query", type="primary") or (query_text and query_text == preset and preset):
            if query_text.strip():
                with st.status("Querying Gemini + SQLite…", expanded=True) as status:
                    result = api_query(query_text)
                    if result.get("error") and "429" in str(result["error"]):
                        status.update(label="Rate limited — retrying…", state="running")
                        import time; time.sleep(2)
                        result = api_query(query_text)
                    status.update(label="Done", state="complete")

                st.markdown("### Answer")
                st.markdown(result.get("answer", "No answer returned."))

                col_sql, col_data = st.columns([2, 3])
                with col_sql:
                    st.markdown("**Generated SQL**")
                    if result.get("sql"):
                        st.code(result["sql"], language="sql")
                with col_data:
                    st.markdown("**Result Data**")
                    if result.get("data"):
                        st.dataframe(pd.DataFrame(result["data"]),
                                     use_container_width=True, hide_index=True)
                    else:
                        st.info("Query returned 0 rows.")
            else:
                st.warning("Enter a question first.")

    with tab_classify:
        st.subheader("Real-Time Ticket Classifier")
        st.caption("Paste a raw customer message and let the AI categorize it.")

        raw_text = st.text_area(
            "Customer message:",
            placeholder="e.g. I was charged twice for my subscription renewal but my invoice only shows one charge.",
            height=100,
        )
        if st.button("Classify", type="primary", key="classify_btn"):
            if raw_text.strip():
                prompt = f"""Classify this support ticket. Return valid JSON only.
Keys: "category" (Billing/Technical/General), "priority" (Low/Medium/High/Critical),
"issue_summary" (one sentence), "explanation" (one sentence why).

Ticket: "{raw_text}" """
                with st.status("Classifying…", expanded=True):
                    result = api_query(prompt)
                    answer = result.get("answer", "")
                    try:
                        parsed = json.loads(answer)
                        rc1, rc2 = st.columns(2)
                        with rc1:
                            st.metric("Category", parsed.get("category", "—"))
                            st.metric("Priority", parsed.get("priority", "—"))
                        with rc2:
                            st.markdown(f"**Summary:** {parsed.get('issue_summary', '—')}")
                            st.markdown(f"**Reasoning:** {parsed.get('explanation', '—')}")
                        st.json(parsed)
                    except Exception:
                        st.markdown(answer)
            else:
                st.warning("Paste a ticket description first.")


# ═══════════════════════════════════════════════════════════════════════════
# PAGE: Anomaly Detector
# ═══════════════════════════════════════════════════════════════════════════
elif page == "Anomaly Detector":
    st.title("Anomaly Detector")
    st.caption("Statistical outliers and SLA violations flagged automatically.")

    # Fetch anomalies
    anomalies_list = []
    try:
        r = requests.get(f"{API_BASE}/anomalies", timeout=10)
        if r.status_code == 200:
            anomalies_list = r.json().get("anomalies", [])
        else:
            raise Exception()
    except Exception:
        try:
            from anomaly_detector import AnomalyDetector
            anomalies_list = AnomalyDetector(db_path=DB_PATH).detect_anomalies()
        except Exception as e:
            st.error(f"Could not load anomalies: {e}")

    if not anomalies_list:
        st.success("No anomalies detected.")
        st.stop()

    adf = pd.DataFrame(anomalies_list)

    # KPI row
    high_n = len(adf[adf["severity"] == "High"])
    med_n = len(adf[adf["severity"] == "Medium"])
    low_n = len(adf[adf["severity"] == "Low"])

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Total Anomalies", len(adf))
    m2.metric("High Severity", high_n)
    m3.metric("Medium", med_n)
    m4.metric("Low", low_n)

    st.divider()

    # AI Case Auditor
    with st.expander("🔎 AI Case Auditor — Deep-dive into a flagged ticket", expanded=False):
        sel_tid = st.selectbox("Select ticket", adf["ticket_id"].unique())
        if st.button("Run AI Audit", type="primary", key="audit_btn"):
            # Load full ticket details
            try:
                conn = _db()
                cur = conn.cursor()
                cur.execute("SELECT * FROM tickets WHERE ticket_id = ?", (sel_tid,))
                tkt = dict(cur.fetchone())
                conn.close()
            except Exception:
                tkt = {}

            anom_reason = adf[adf["ticket_id"] == sel_tid].iloc[0]["reason"]
            prompt = f"""You are an SLA auditor. Audit ticket {sel_tid}:
{json.dumps(tkt, indent=2, default=str)}
Flagged reason: {anom_reason}
Write: 1) Root cause 2) Remediation 3) Agent coaching tip. Be concise."""

            with st.status(f"Auditing {sel_tid}…", expanded=True):
                result = api_query(prompt)
                st.markdown(result.get("answer", "No response."))

    # CSV Export
    csv_bytes = adf.to_csv(index=False).encode()
    st.download_button("📥 Export anomalies CSV", csv_bytes,
                       f"anomalies_{datetime.now():%Y%m%d}.csv", "text/csv")

    # Tabs: table + charts
    tab_tbl, tab_viz = st.tabs(["📋 Flagged Tickets", "📊 Insights"])

    with tab_tbl:
        fc1, fc2, fc3 = st.columns(3)
        with fc1:
            sev_filter = st.multiselect("Severity", ["High", "Medium", "Low"],
                                        default=["High", "Medium", "Low"])
        with fc2:
            type_filter = st.multiselect("Type", list(adf["anomaly_type"].unique()),
                                         default=list(adf["anomaly_type"].unique()))
        with fc3:
            id_search = st.text_input("Search ticket ID", key="anom_search")

        view = adf[adf["severity"].isin(sev_filter) & adf["anomaly_type"].isin(type_filter)]
        if id_search:
            view = view[view["ticket_id"].str.contains(id_search, case=False)]

        st.caption(f"Showing {len(view)} of {len(adf)} anomalies")
        display_cols = ["ticket_id", "severity", "anomaly_type", "category",
                        "priority", "status", "agent_id", "reason"]
        st.dataframe(view[display_cols], use_container_width=True, hide_index=True)

    with tab_viz:
        vc1, vc2 = st.columns(2)
        with vc1:
            st.subheader("Anomalies per Agent")
            ag_a = adf.groupby("agent_id").size().reset_index(name="count").sort_values("count", ascending=False)
            fig_ag = px.bar(ag_a, x="agent_id", y="count", color="count",
                            color_continuous_scale="Reds", template="plotly_white")
            fig_ag.update_layout(margin=dict(t=10, b=10), height=300,
                                 paper_bgcolor="rgba(0,0,0,0)")
            st.plotly_chart(fig_ag, use_container_width=True)

        with vc2:
            st.subheader("Anomalies by Category")
            cat_a = adf.groupby("category").size().reset_index(name="count")
            fig_ca = px.pie(cat_a, values="count", names="category", hole=0.4,
                            template="plotly_white",
                            color_discrete_sequence=px.colors.qualitative.Set2)
            fig_ca.update_layout(margin=dict(t=10, b=10), height=300,
                                 paper_bgcolor="rgba(0,0,0,0)")
            st.plotly_chart(fig_ca, use_container_width=True)


# ═══════════════════════════════════════════════════════════════════════════
# PAGE: Ticket Explorer
# ═══════════════════════════════════════════════════════════════════════════
elif page == "Ticket Explorer":
    st.title("Ticket Explorer")
    st.caption("Browse and filter the full ticket database.")

    try:
        df = load_tickets()
    except Exception as e:
        st.error(f"Could not load tickets: {e}")
        st.stop()

    # Filters
    fc1, fc2, fc3, fc4 = st.columns(4)
    with fc1:
        cat_f = st.selectbox("Category", ["All"] + sorted(df["category"].unique()))
    with fc2:
        stat_f = st.selectbox("Status", ["All"] + sorted(df["status"].unique()))
    with fc3:
        pri_f = st.selectbox("Priority", ["All"] + sorted(df["priority"].unique()))
    with fc4:
        text_f = st.text_input("Search issue text")

    view = df.copy()
    if cat_f != "All":
        view = view[view["category"] == cat_f]
    if stat_f != "All":
        view = view[view["status"] == stat_f]
    if pri_f != "All":
        view = view[view["priority"] == pri_f]
    if text_f:
        view = view[view["issue_summary"].str.contains(text_f, case=False, na=False)]

    st.caption(f"{len(view)} tickets match")

    csv_data = view.to_csv(index=False).encode()
    st.download_button("📥 Export filtered tickets CSV", csv_data,
                       f"tickets_{datetime.now():%Y%m%d}.csv", "text/csv")

    st.dataframe(view, use_container_width=True, hide_index=True)
