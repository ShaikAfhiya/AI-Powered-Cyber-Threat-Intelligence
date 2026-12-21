"""
Phase 10: AI Cyber Threat Intelligence — Dark-Theme SOC Dashboard (Streamlit)

Covers all 8 dashboard sections:
1. Dashboard Overview
2. Live Threat Feed
3. Vulnerability Explorer
4. AI Risk Analysis
5. Anomaly Monitoring
6. AI Cybersecurity Assistant
7. Knowledge Graph
8. Analytics

Run from the project root folder:
    streamlit run frontend/dashboard.py
"""

import json
import sys
from pathlib import Path

import pandas as pd
import plotly.express as px
import requests
import streamlit as st

# Ensure project root is importable when running via `streamlit run frontend/dashboard.py`
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from database.db import get_connection
from genai.assistant import ask_assistant
from graph.threat_graph import build_threat_graph, create_plotly_graph, get_graph_summary
from main import run_phase2_pipeline
from utils.config import BASE_DIR, DB_PATH

FASTAPI_URL = "http://127.0.0.1:8000"
MODEL_META_PATH = BASE_DIR / "models" / "model_metadata.json"

st.set_page_config(
    page_title="AI Cyber Threat Intelligence SOC",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Modern dark cybersecurity theme styling
st.markdown(
    """
    <style>
        .stApp {
            background-color: #0b1120;
            color: #e2e8f0;
        }
        [data-testid="stSidebar"] {
            background-color: #111827;
            border-right: 1px solid #1e293b;
        }
        [data-testid="stMetric"] {
            background-color: #111827;
            border: 1px solid #1e293b;
            border-radius: 10px;
            padding: 14px 16px;
        }
        .soc-banner {
            background: linear-gradient(90deg, #0f172a 0%, #1e293b 100%);
            border: 1px solid #334155;
            border-left: 4px solid #38bdf8;
            border-radius: 10px;
            padding: 14px 18px;
            margin-bottom: 18px;
        }
        .risk-pill {
            display: inline-block;
            padding: 3px 10px;
            border-radius: 999px;
            font-size: 0.8rem;
            font-weight: 600;
            margin-right: 6px;
        }
        .risk-critical { background-color: #7f1d1d; color: #fecaca; }
        .risk-high { background-color: #7c2d12; color: #fed7aa; }
        .risk-medium { background-color: #713f12; color: #fef08a; }
        .risk-low { background-color: #14532d; color: #bbf7d0; }
        .risk-unscored { background-color: #334155; color: #e2e8f0; }
    </style>
    """,
    unsafe_allow_html=True,
)


def table_exists(conn, table_name):
    row = conn.execute(
        "SELECT name FROM sqlite_master WHERE type='table' AND name=?",
        (table_name,),
    ).fetchone()
    return row is not None


def load_dashboard_data():
    """Load all available SQLite tables safely (even if some later phases haven't been run yet)."""
    empty = {
        "vulns": pd.DataFrame(),
        "urls": pd.DataFrame(),
        "anomalies": pd.DataFrame(),
        "logs": pd.DataFrame(),
    }
    if not DB_PATH.exists():
        return empty

    conn = get_connection()
    try:
        vulns = pd.read_sql_query("SELECT * FROM vulnerabilities", conn) if table_exists(conn, "vulnerabilities") else pd.DataFrame()
        if not vulns.empty and table_exists(conn, "ml_predictions"):
            ml_df = pd.read_sql_query(
                "SELECT cve_id, predicted_priority AS ml_predicted_priority, "
                "confidence AS ml_confidence, model_name AS ml_model_name "
                "FROM ml_predictions",
                conn,
            )
            vulns = vulns.merge(ml_df, on="cve_id", how="left")

        if not vulns.empty and table_exists(conn, "nlp_analysis"):
            nlp_df = pd.read_sql_query(
                "SELECT cve_id, attack_type, weakness_hint, potential_impact, "
                "nlp_attack_vector, affected_technology, transformer_entities "
                "FROM nlp_analysis",
                conn,
            )
            vulns = vulns.merge(nlp_df, on="cve_id", how="left")

        urls = pd.read_sql_query("SELECT * FROM malicious_urls", conn) if table_exists(conn, "malicious_urls") else pd.DataFrame()
        anomalies = pd.read_sql_query("SELECT * FROM anomalies", conn) if table_exists(conn, "anomalies") else pd.DataFrame()
        logs = pd.read_sql_query("SELECT * FROM collection_logs ORDER BY id DESC LIMIT 10", conn) if table_exists(conn, "collection_logs") else pd.DataFrame()

        return {"vulns": vulns, "urls": urls, "anomalies": anomalies, "logs": logs}
    finally:
        conn.close()


def check_fastapi_online():
    """Return True if the FastAPI backend is reachable."""
    try:
        resp = requests.get(f"{FASTAPI_URL}/", timeout=1.5)
        return resp.status_code == 200
    except requests.RequestException:
        return False


def severity_badge_html(severity):
    sev = str(severity or "UNSCORED").upper()
    css_class = {
        "CRITICAL": "risk-critical",
        "HIGH": "risk-high",
        "MEDIUM": "risk-medium",
        "LOW": "risk-low",
    }.get(sev, "risk-unscored")
    return f'<span class="risk-pill {css_class}">{sev}</span>'


def render_overview(data):
    st.markdown(
        '<div class="soc-banner"><h3 style="margin:0;">🛡️ Cyber Threat Intelligence Overview</h3>'
        '<p style="margin:4px 0 0 0; color:#94a3b8;">Defensive monitoring powered by NVD, CISA KEV, FIRST EPSS, URLhaus & Hybrid AI</p></div>',
        unsafe_allow_html=True,
    )

    vulns = data["vulns"]
    urls = data["urls"]
    anomalies = data["anomalies"]
    logs = data["logs"]

    if vulns.empty:
        st.warning("No vulnerability records found yet. Click **Refresh Live Feeds** in the sidebar or run `python main.py`.")
        return

    severities = vulns["cvss_severity"].fillna("UNSCORED").str.upper()
    flagged_anoms = int((anomalies["is_anomaly"] == 1).sum()) if not anomalies.empty else 0

    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Total Vulnerabilities", len(vulns))
    c2.metric("Critical (CVSS)", int((severities == "CRITICAL").sum()))
    c3.metric("High (CVSS)", int((severities == "HIGH").sum()))
    c4.metric("Known Exploited (KEV)", int((vulns["is_known_exploited"].fillna(0) == 1).sum()))
    c5.metric("Flagged Anomalies", flagged_anoms)

    left, right = st.columns([3, 2])
    with left:
        sev_df = severities.value_counts().reset_index()
        sev_df.columns = ["severity", "count"]
        fig = px.bar(
            sev_df,
            x="severity",
            y="count",
            color="severity",
            color_discrete_map={
                "CRITICAL": "#ef4444",
                "HIGH": "#f97316",
                "MEDIUM": "#eab308",
                "LOW": "#22c55e",
                "UNSCORED": "#64748b",
            },
            title="Official CVSS Severity Distribution",
            template="plotly_dark",
        )
        st.plotly_chart(fig, use_container_width=True)

    with right:
        st.subheader("Data Sources")
        src_counts = vulns["source"].fillna("UNKNOWN").value_counts().reset_index()
        src_counts.columns = ["Source", "Records"]
        st.dataframe(src_counts, use_container_width=True, hide_index=True)
        st.caption(f"URLhaus malicious URL indicators stored: **{len(urls)}**")

    st.subheader("Recent Collection Updates")
    if not logs.empty:
        st.dataframe(logs[["run_at", "source", "records_fetched", "records_saved", "status"]], use_container_width=True, hide_index=True)
    else:
        st.info("No collection logs recorded yet.")


def render_live_feed(data):
    st.header("📡 Live Threat Feed")
    vulns = data["vulns"]
    if vulns.empty:
        st.warning("Database is empty. Run `python main.py` or click Refresh Live Feeds.")
        return

    c1, c2, c3 = st.columns([2, 1, 1])
    sev_filter = c1.multiselect("Filter by Severity", ["CRITICAL", "HIGH", "MEDIUM", "LOW", "UNSCORED"], default=[])
    kev_only = c2.checkbox("Only CISA KEV (Exploited)")
    limit = c3.slider("Max rows", 10, 200, 50)

    view = vulns.copy()
    if sev_filter:
        view = view[view["cvss_severity"].fillna("UNSCORED").str.upper().isin(sev_filter)]
    if kev_only:
        view = view[view["is_known_exploited"].fillna(0) == 1]

    view = view.sort_values("published", ascending=False).head(limit)
    cols = [c for c in ["cve_id", "published", "cvss_score", "cvss_severity", "epss_score", "is_known_exploited", "vendor", "product", "source"] if c in view.columns]
    st.dataframe(view[cols], use_container_width=True, hide_index=True)


def render_explorer(data):
    st.header("🔍 Vulnerability Explorer")
    vulns = data["vulns"]
    if vulns.empty:
        st.warning("Database is empty. Run `python main.py` first.")
        return

    query = st.text_input("Search by CVE ID, vendor, product, or keyword", placeholder="e.g. CVE-2024 or apache")
    filtered = vulns.copy()
    if query:
        term = query.strip().lower()
        mask = (
            filtered["cve_id"].fillna("").str.lower().str.contains(term, regex=False)
            | filtered["vendor"].fillna("").str.lower().str.contains(term, regex=False)
            | filtered["product"].fillna("").str.lower().str.contains(term, regex=False)
            | filtered["description"].fillna("").str.lower().str.contains(term, regex=False)
        )
        filtered = filtered[mask]

    if filtered.empty:
        st.info("No matching vulnerabilities found.")
        return

    selected_id = st.selectbox("Select CVE to inspect", filtered["cve_id"].tolist())
    row = filtered[filtered["cve_id"] == selected_id].iloc[0]

    kev_badge = '<span class="risk-pill risk-critical">CISA KEV EXPLOITED</span>' if int(row.get("is_known_exploited") or 0) == 1 else ""
    st.markdown(f"### {row['cve_id']} &nbsp; {severity_badge_html(row.get('cvss_severity'))} {kev_badge}", unsafe_allow_html=True)

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Official CVSS", f"{row.get('cvss_score')}" if pd.notna(row.get("cvss_score")) else "Unscored")
    c2.metric("Official EPSS", f"{float(row['epss_score']):.4f}" if pd.notna(row.get("epss_score")) else "N/A")
    c3.metric("Weakness (CWE)", row.get("cwe_id") or "N/A")
    c4.metric("ML Priority (Pred.)", row.get("ml_predicted_priority") if pd.notna(row.get("ml_predicted_priority")) else "Not Run")

    st.subheader("Description")
    st.write(row.get("description") or "No description available.")

    col_a, col_b = st.columns(2)
    with col_a:
        st.subheader("Affected Software & Source")
        st.write(f"- **Vendor:** {row.get('vendor') or 'Unknown'}")
        st.write(f"- **Product:** {row.get('product') or 'Unknown'}")
        st.write(f"- **Attack Vector:** {row.get('attack_vector') or 'Not specified'}")
        st.write(f"- **Source:** {row.get('source') or 'NVD'}")
        st.write(f"- **Published:** {row.get('published') or 'Unknown'}")
        st.write(f"- **Collected At:** {row.get('collected_at') or 'Unknown'}")
        if row.get("reference_url"):
            st.markdown(f"- **Reference:** [{row['reference_url']}]({row['reference_url']})")

    with col_b:
        st.subheader("Exploitation Evidence & NLP Insights")
        if int(row.get("is_known_exploited") or 0) == 1:
            st.error(f"**CISA Required Action:** {row.get('cisa_required_action') or 'Review vendor advisory'}")
            st.write(f"- **CISA Due Date:** {row.get('cisa_due_date') or 'N/A'}")
            st.write(f"- **Ransomware Use:** {row.get('cisa_ransomware_use') or 'Unknown'}")
        else:
            st.success("Not currently listed in the CISA KEV catalog.")

        if pd.notna(row.get("attack_type")):
            st.write(f"- **NLP Attack Type:** {row.get('attack_type')}")
            st.write(f"- **NLP Impact:** {row.get('potential_impact')}")
            st.write(f"- **NLP Tech Hint:** {row.get('affected_technology')}")


def render_ai_risk(data):
    st.header("🤖 AI Risk Analysis (ML Predictions)")
    st.caption("ML predictions are clearly separated from official NVD CVSS and FIRST EPSS scores.")

    vulns = data["vulns"]
    if vulns.empty or "ml_predicted_priority" not in vulns.columns or vulns["ml_predicted_priority"].isna().all():
        st.info("No ML predictions found yet. Run:\n```powershell\npython -m machine_learning.train_model\npython -m machine_learning.predict\n```")
        return

    if MODEL_META_PATH.exists():
        with open(MODEL_META_PATH, "r", encoding="utf-8") as file:
            meta = json.load(file)
        bm = meta.get("best_metrics", {})
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Selected Model", meta.get("model_name", "N/A"))
        c2.metric("Test Accuracy", f"{bm.get('accuracy', 0):.3f}")
        c3.metric("Weighted F1", f"{bm.get('f1_score', 0):.3f}")
        c4.metric("Train / Test Rows", f"{meta.get('train_rows', 0)} / {meta.get('test_rows', 0)}")

    pred_df = vulns.dropna(subset=["ml_predicted_priority"]).copy()
    fig = px.bar(
        pred_df["ml_predicted_priority"].value_counts().reset_index().rename(columns={"ml_predicted_priority": "priority", "count": "count"}),
        x="priority",
        y="count",
        color="priority",
        title="ML Predicted Priority Distribution",
        template="plotly_dark",
    )
    st.plotly_chart(fig, use_container_width=True)

    show_cols = [c for c in ["cve_id", "cvss_severity", "cvss_score", "epss_score", "is_known_exploited", "ml_predicted_priority", "ml_confidence"] if c in pred_df.columns]
    st.subheader("Official Scores vs. ML Prediction")
    st.dataframe(pred_df[show_cols].head(100), use_container_width=True, hide_index=True)


def render_anomalies(data):
    st.header("🚨 Anomaly Monitoring (Isolation Forest)")
    st.info("Disclaimer: A flagged anomaly means a pattern looks statistically unusual compared to baseline data. It is **not** automatically a cyberattack.")

    anomalies = data["anomalies"]
    if anomalies.empty:
        st.warning("No anomaly records yet. Run `python -m deep_learning.anomaly_detection`.")
        return

    only_flagged = st.checkbox("Show only flagged anomalies", value=True)
    view = anomalies[anomalies["is_anomaly"] == 1] if only_flagged else anomalies
    view = view.sort_values("anomaly_score", ascending=False)

    daily = anomalies[anomalies["anomaly_type"] == "daily_activity"].copy()
    if not daily.empty:
        daily["status"] = daily["is_anomaly"].map({1: "Anomaly", 0: "Normal"})
        fig = px.scatter(
            daily,
            x="entity_key",
            y="anomaly_score",
            color="status",
            color_discrete_map={"Anomaly": "#ef4444", "Normal": "#38bdf8"},
            hover_data=["metrics_summary", "reason"],
            title="Daily Vulnerability Anomaly Scores",
            labels={"entity_key": "Date", "anomaly_score": "Anomaly Score (Higher = More Unusual)"},
            template="plotly_dark",
        )
        st.plotly_chart(fig, use_container_width=True)

    st.dataframe(
        view[["anomaly_type", "entity_key", "anomaly_score", "is_anomaly", "metrics_summary", "reason"]],
        use_container_width=True,
        hide_index=True,
    )


def render_assistant():
    st.header("💬 AI Cybersecurity Assistant (RAG + Gemini)")
    st.caption("Answers strictly from your collected threat intelligence database with source citations. Defensive guidance only.")

    if "chat_history" not in st.session_state:
        st.session_state["chat_history"] = []

    for msg in st.session_state["chat_history"]:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if msg.get("sources"):
                with st.expander("Evidence sources used"):
                    for src in msg["sources"]:
                        kev = " | CISA KEV" if src.get("is_known_exploited") == 1 else ""
                        url = src.get("reference_url", "")
                        st.markdown(f"- **{src['cve_id']}** [{src['cvss_severity']}{kev}] ({src['source']}) — [{url}]({url})")

    prompt = st.chat_input("Ask about a CVE, affected software, exploitation status, or defensive mitigation...")
    if prompt:
        st.session_state["chat_history"].append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)

        with st.chat_message("assistant"):
            with st.spinner("Retrieving evidence and consulting Gemini..."):
                result = ask_assistant(prompt, top_k=5)
            st.markdown(result["answer"])
            if result["sources"]:
                with st.expander("Evidence sources used"):
                    for src in result["sources"]:
                        kev = " | CISA KEV" if src.get("is_known_exploited") == 1 else ""
                        url = src.get("reference_url", "")
                        st.markdown(f"- **{src['cve_id']}** [{src['cvss_severity']}{kev}] ({src['source']}) — [{url}]({url})")

        st.session_state["chat_history"].append({
            "role": "assistant",
            "content": result["answer"],
            "sources": result["sources"],
        })


def render_knowledge_graph():
    st.header("🕸️ Threat Knowledge Graph (NetworkX)")
    c1, c2, c3 = st.columns([1, 1, 2])
    max_cves = c1.slider("Max CVEs in graph", 10, 80, 35)
    only_kev = c2.checkbox("Only CISA KEV", value=False)
    search_term = c3.text_input("Filter by CVE, vendor, product, or CWE", value="")

    G = build_threat_graph(max_cves=max_cves, only_kev=only_kev, search_term=search_term or None)
    summary = get_graph_summary(G)

    m1, m2, m3 = st.columns(3)
    m1.metric("Total Nodes", summary["total_nodes"])
    m2.metric("Total Edges", summary["total_edges"])
    m3.metric("Node Types", len(summary["node_types"]))

    fig = create_plotly_graph(G)
    fig.update_layout(height=600)
    st.plotly_chart(fig, use_container_width=True)

    if summary["top_hubs"]:
        st.subheader("Top Connected Hubs")
        hubs_df = pd.DataFrame(summary["top_hubs"], columns=["Node", "Connections"])
        st.dataframe(hubs_df, use_container_width=True, hide_index=True)


def render_analytics(data):
    st.header("📊 Threat Analytics")
    vulns = data["vulns"]
    if vulns.empty:
        st.warning("No data available yet. Run `python main.py` first.")
        return

    # 1. Trend over time
    trend = vulns.copy()
    trend["pub_date"] = pd.to_datetime(trend["published"], errors="coerce", utc=True).dt.strftime("%Y-%m-%d")
    trend = trend.dropna(subset=["pub_date"]).groupby("pub_date")["cve_id"].count().reset_index()
    trend.columns = ["Date", "CVEs"]
    if not trend.empty:
        fig_trend = px.line(trend, x="Date", y="CVEs", markers=True, title="Vulnerability Publication Trend", template="plotly_dark")
        st.plotly_chart(fig_trend, use_container_width=True)

    col1, col2 = st.columns(2)
    with col1:
        vendors = vulns["vendor"].dropna().value_counts().head(10).reset_index()
        vendors.columns = ["Vendor", "Count"]
        if not vendors.empty:
            fig_v = px.bar(vendors.sort_values("Count"), x="Count", y="Vendor", orientation="h", title="Top 10 Vendors", template="plotly_dark")
            st.plotly_chart(fig_v, use_container_width=True)

    with col2:
        cwes = vulns["cwe_id"].dropna().value_counts().head(10).reset_index()
        cwes.columns = ["CWE", "Count"]
        if not cwes.empty:
            fig_c = px.bar(cwes.sort_values("Count"), x="Count", y="CWE", orientation="h", title="Top 10 CWE Weaknesses", template="plotly_dark")
            st.plotly_chart(fig_c, use_container_width=True)

    # 2. Exploitation probability vs severity
    scat = vulns.dropna(subset=["cvss_score", "epss_score"]).copy()
    if not scat.empty:
        scat["Status"] = scat["is_known_exploited"].map({1: "CISA KEV (Exploited)", 0: "Not in KEV"})
        fig_s = px.scatter(
            scat,
            x="cvss_score",
            y="epss_score",
            color="Status",
            hover_data=["cve_id", "vendor", "product"],
            title="CVSS Severity vs. EPSS Exploitation Probability",
            template="plotly_dark",
        )
        st.plotly_chart(fig_s, use_container_width=True)


def main():
    with st.sidebar:
        st.title("🛡️ SOC Navigation")
        page = st.radio(
            "Go to",
            [
                "Dashboard Overview",
                "Live Threat Feed",
                "Vulnerability Explorer",
                "AI Risk Analysis",
                "Anomaly Monitoring",
                "AI Cybersecurity Assistant",
                "Knowledge Graph",
                "Analytics",
            ],
        )

        st.divider()
        if st.button("🔄 Refresh Live Feeds", use_container_width=True):
            with st.spinner("Collecting live data from NVD, CISA KEV, EPSS, and URLhaus..."):
                run_phase2_pipeline()
            st.success("Collection finished! Reloading dashboard...")
            st.rerun()

        api_online = check_fastapi_online()
        st.caption(f"FastAPI Backend: {'🟢 Online' if api_online else '⚪ Offline (direct SQLite mode)'}")
        st.caption("Defensive cybersecurity tool only.")

    data = load_dashboard_data()

    if page == "Dashboard Overview":
        render_overview(data)
    elif page == "Live Threat Feed":
        render_live_feed(data)
    elif page == "Vulnerability Explorer":
        render_explorer(data)
    elif page == "AI Risk Analysis":
        render_ai_risk(data)
    elif page == "Anomaly Monitoring":
        render_anomalies(data)
    elif page == "AI Cybersecurity Assistant":
        render_assistant()
    elif page == "Knowledge Graph":
        render_knowledge_graph()
    elif page == "Analytics":
        render_analytics(data)


if __name__ == "__main__":
    main()
