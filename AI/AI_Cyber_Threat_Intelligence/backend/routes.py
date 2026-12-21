"""
Phase 9: FastAPI Backend REST API

Connects our SQLite database, ML predictions, NLP insights, Isolation Forest
anomalies, NetworkX Knowledge Graph, and Gemini RAG Assistant behind clean,
documented HTTP endpoints (with automatic Swagger UI at /docs!).

Run from the project root folder:
    uvicorn backend.routes:app --reload
"""

import sqlite3
from typing import Optional

import pandas as pd
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from database.db import get_connection
from genai.assistant import ask_assistant
from graph.threat_graph import build_threat_graph, get_graph_summary
from main import run_phase2_pipeline
from utils.config import DB_PATH

app = FastAPI(
    title="AI Cyber Threat Intelligence API",
    description="Defensive cybersecurity threat intelligence, ML risk triage, anomaly detection, RAG assistant, and knowledge graph API.",
    version="1.0.0",
)

# Allow local Streamlit frontend to call FastAPI cleanly
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class AssistantRequest(BaseModel):
    question: str
    top_k: int = 5


def table_exists(conn, table_name):
    """Check whether an optional SQLite table exists yet."""
    cursor = conn.cursor()
    cursor.execute(
        "SELECT name FROM sqlite_master WHERE type='table' AND name=?",
        (table_name,),
    )
    return cursor.fetchone() is not None


def load_enriched_df():
    """Load vulnerabilities merged with optional ML & NLP tables."""
    if not DB_PATH.exists():
        return pd.DataFrame()

    conn = get_connection()
    try:
        if not table_exists(conn, "vulnerabilities"):
            return pd.DataFrame()

        df = pd.read_sql_query("SELECT * FROM vulnerabilities", conn)
        if df.empty:
            return df

        if table_exists(conn, "ml_predictions"):
            ml_df = pd.read_sql_query(
                "SELECT cve_id, predicted_priority AS ml_predicted_priority, "
                "confidence AS ml_confidence, model_name AS ml_model_name "
                "FROM ml_predictions",
                conn,
            )
            df = df.merge(ml_df, on="cve_id", how="left")

        if table_exists(conn, "nlp_analysis"):
            nlp_df = pd.read_sql_query(
                "SELECT cve_id, attack_type, weakness_hint, potential_impact, "
                "nlp_attack_vector, affected_technology, transformer_entities "
                "FROM nlp_analysis",
                conn,
            )
            df = df.merge(nlp_df, on="cve_id", how="left")

        return df.astype(object).where(pd.notna(df), None)
    finally:
        conn.close()


@app.get("/")
def health_check():
    """Simple health check endpoint."""
    return {
        "status": "ok",
        "service": "AI Cyber Threat Intelligence API",
        "docs": "/docs",
    }


@app.get("/api/overview")
def get_overview():
    """Dashboard summary metrics and recent collection logs."""
    df = load_enriched_df()
    url_count = 0
    anomaly_count = 0
    logs = []

    if DB_PATH.exists():
        conn = get_connection()
        try:
            if table_exists(conn, "malicious_urls"):
                url_count = conn.execute("SELECT COUNT(*) FROM malicious_urls").fetchone()[0]
            if table_exists(conn, "anomalies"):
                anomaly_count = conn.execute("SELECT COUNT(*) FROM anomalies WHERE is_anomaly = 1").fetchone()[0]
            if table_exists(conn, "collection_logs"):
                log_rows = conn.execute(
                    "SELECT source, records_fetched, records_saved, status, message, run_at "
                    "FROM collection_logs ORDER BY id DESC LIMIT 8"
                ).fetchall()
                logs = [dict(r) for r in log_rows]
        except sqlite3.Error:
            pass
        finally:
            conn.close()

    if df.empty:
        return {
            "total_vulnerabilities": 0,
            "critical_count": 0,
            "high_count": 0,
            "known_exploited_count": 0,
            "malicious_urls_count": url_count,
            "anomaly_count": anomaly_count,
            "recent_logs": logs,
        }

    severities = df["cvss_severity"].fillna("UNSCORED").str.upper()
    return {
        "total_vulnerabilities": int(len(df)),
        "critical_count": int((severities == "CRITICAL").sum()),
        "high_count": int((severities == "HIGH").sum()),
        "known_exploited_count": int((df["is_known_exploited"].fillna(0) == 1).sum()),
        "malicious_urls_count": int(url_count),
        "anomaly_count": int(anomaly_count),
        "recent_logs": logs,
    }


@app.get("/api/vulnerabilities")
def list_vulnerabilities(
    search: Optional[str] = Query(default=None, description="Search CVE ID, vendor, product, or description"),
    severity: Optional[str] = Query(default=None, description="CRITICAL, HIGH, MEDIUM, LOW, UNSCORED"),
    only_kev: bool = Query(default=False, description="Only CISA Known Exploited Vulnerabilities"),
    limit: int = Query(default=50, ge=1, le=500),
):
    """Return filtered vulnerabilities with optional ML and NLP enrichments."""
    df = load_enriched_df()
    if df.empty:
        return {"count": 0, "items": []}

    if search:
        term = search.strip().lower()
        mask = (
            df["cve_id"].fillna("").str.lower().str.contains(term, regex=False)
            | df["vendor"].fillna("").str.lower().str.contains(term, regex=False)
            | df["product"].fillna("").str.lower().str.contains(term, regex=False)
            | df["description"].fillna("").str.lower().str.contains(term, regex=False)
        )
        df = df[mask]

    if severity:
        df = df[df["cvss_severity"].fillna("UNSCORED").str.upper() == severity.strip().upper()]

    if only_kev:
        df = df[df["is_known_exploited"].fillna(0) == 1]

    # Sort newest first
    if "published" in df.columns:
        df = df.sort_values("published", ascending=False)

    items = df.head(limit).to_dict(orient="records")
    return {"count": len(items), "items": items}


@app.get("/api/vulnerabilities/{cve_id}")
def get_vulnerability_detail(cve_id: str):
    """Return full details for one specific CVE ID."""
    target = cve_id.strip().upper()
    df = load_enriched_df()
    if df.empty:
        raise HTTPException(status_code=404, detail="Database is empty. Run collection first.")

    matched = df[df["cve_id"] == target]
    if matched.empty:
        raise HTTPException(status_code=404, detail=f"{target} not found in database.")

    return matched.iloc[0].to_dict()


@app.get("/api/anomalies")
def list_anomalies(only_flagged: bool = Query(default=False)):
    """Return Isolation Forest anomaly monitoring records."""
    if not DB_PATH.exists():
        return {"count": 0, "items": []}

    conn = get_connection()
    try:
        if not table_exists(conn, "anomalies"):
            return {"count": 0, "items": []}

        sql = "SELECT * FROM anomalies"
        if only_flagged:
            sql += " WHERE is_anomaly = 1"
        sql += " ORDER BY is_anomaly DESC, anomaly_score DESC"

        rows = conn.execute(sql).fetchall()
        items = [dict(r) for r in rows]
        return {"count": len(items), "items": items}
    finally:
        conn.close()


@app.get("/api/malicious-urls")
def list_malicious_urls(limit: int = Query(default=50, ge=1, le=500)):
    """Return URLhaus malware indicator records."""
    if not DB_PATH.exists():
        return {"count": 0, "items": []}

    conn = get_connection()
    try:
        if not table_exists(conn, "malicious_urls"):
            return {"count": 0, "items": []}

        rows = conn.execute(
            "SELECT * FROM malicious_urls ORDER BY date_added DESC LIMIT ?",
            (limit,),
        ).fetchall()
        items = [dict(r) for r in rows]
        return {"count": len(items), "items": items}
    finally:
        conn.close()


@app.get("/api/graph/summary")
def graph_summary(
    max_cves: int = Query(default=35, ge=5, le=100),
    only_kev: bool = Query(default=False),
    search: Optional[str] = Query(default=None),
):
    """Return summary stats for the NetworkX threat knowledge graph."""
    G = build_threat_graph(max_cves=max_cves, only_kev=only_kev, search_term=search)
    return get_graph_summary(G)


@app.post("/api/assistant/ask")
def ask_cyber_assistant(payload: AssistantRequest):
    """Answer a defensive cybersecurity question using RAG + Gemini."""
    question = payload.question.strip()
    if not question:
        raise HTTPException(status_code=400, detail="Question cannot be empty.")
    return ask_assistant(question, top_k=payload.top_k)


@app.post("/api/collect/refresh")
def refresh_threat_data():
    """Run the Phase 2 live data collection pipeline on demand."""
    try:
        run_phase2_pipeline()
        return {"status": "ok", "message": "Live threat intelligence collection finished."}
    except Exception as err:
        raise HTTPException(status_code=500, detail=str(err))
