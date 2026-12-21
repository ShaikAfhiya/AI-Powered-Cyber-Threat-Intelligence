"""
Phase 7: Build & Save FAISS Vector Index from Collected Threat Intelligence

Why FAISS?
- Stores text embeddings (numeric meaning vectors) locally on disk.
- Lets our AI assistant quickly find the most relevant CVEs for any question
  before calling Gemini (Retrieval-Augmented Generation / RAG).

Run from the project root folder:
    python -m genai.embeddings
"""

import os
import time

import pandas as pd
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_google_genai import GoogleGenerativeAIEmbeddings

from database.db import get_connection
from utils.config import DATA_DIR, DB_PATH, get_env_key

FAISS_INDEX_DIR = DATA_DIR / "faiss_index"


def get_embedding_model():
    """Initialize Gemini embeddings using GEMINI_API_KEY from .env."""
    api_key = get_env_key("GEMINI_API_KEY")
    if not api_key:
        print("ERROR: GEMINI_API_KEY is empty in your .env file.")
        print("Get a free key from https://aistudio.google.com/ and paste it into .env.")
        return None

    model_name = os.getenv("GEMINI_EMBEDDING_MODEL", "gemini-embedding-001").strip()
    return GoogleGenerativeAIEmbeddings(
        model=model_name,
        google_api_key=api_key,
    )


def table_exists(conn, table_name):
    """Check safely whether an optional SQLite table exists."""
    cursor = conn.cursor()
    cursor.execute(
        "SELECT name FROM sqlite_master WHERE type='table' AND name=?",
        (table_name,),
    )
    return cursor.fetchone() is not None


def load_enriched_vulnerabilities():
    """Load vulnerabilities plus optional ML and NLP insights from SQLite."""
    if not DB_PATH.exists():
        print(f"Database not found at: {DB_PATH}. Run `python main.py` first.")
        return pd.DataFrame()

    conn = get_connection()
    df = pd.read_sql_query("SELECT * FROM vulnerabilities", conn)
    if df.empty:
        conn.close()
        return df

    if table_exists(conn, "ml_predictions"):
        ml_df = pd.read_sql_query(
            "SELECT cve_id, predicted_priority AS ml_predicted_priority, confidence AS ml_confidence FROM ml_predictions",
            conn,
        )
        df = df.merge(ml_df, on="cve_id", how="left")

    if table_exists(conn, "nlp_analysis"):
        nlp_df = pd.read_sql_query(
            "SELECT cve_id, attack_type, potential_impact, affected_technology FROM nlp_analysis",
            conn,
        )
        df = df.merge(nlp_df, on="cve_id", how="left")

    conn.close()
    return df.astype(object).where(pd.notna(df), None)


def row_to_document(row):
    """Convert one vulnerability record into a readable LangChain Document."""
    cve_id = row.get("cve_id", "UNKNOWN")
    source = row.get("source") or "NVD"
    ref_url = row.get("reference_url") or f"https://nvd.nist.gov/vuln/detail/{cve_id}"
    kev_status = "Yes (CISA KEV)" if row.get("is_known_exploited") == 1 else "No / Not listed in CISA KEV"

    lines = [
        f"CVE ID: {cve_id}",
        f"Source: {source}",
        f"Published: {row.get('published') or 'Unknown'}",
        f"Description: {row.get('description') or 'No description available.'}",
        f"Official CVSS Score: {row.get('cvss_score')} ({row.get('cvss_severity') or 'UNSCORED'})",
        f"Attack Vector: {row.get('attack_vector') or 'Not specified'}",
        f"Weakness (CWE): {row.get('cwe_id') or 'Not specified'}",
        f"Vendor / Product: {row.get('vendor') or 'Unknown'} / {row.get('product') or 'Unknown'}",
        f"Known Exploited: {kev_status}",
        f"Official EPSS Score: {row.get('epss_score')} (Percentile: {row.get('epss_percentile')})",
    ]

    if row.get("cisa_required_action"):
        lines.append(f"CISA Remediation Action: {row['cisa_required_action']}")
    if row.get("cisa_due_date"):
        lines.append(f"CISA Due Date: {row['cisa_due_date']}")
    if row.get("cisa_ransomware_use"):
        lines.append(f"Known Ransomware Use: {row['cisa_ransomware_use']}")
    if row.get("ml_predicted_priority"):
        lines.append(
            f"ML Predicted Priority (separate from official CVSS): "
            f"{row['ml_predicted_priority']} (confidence: {row.get('ml_confidence')})"
        )
    if row.get("attack_type"):
        lines.append(f"NLP Attack Type: {row['attack_type']}")
    if row.get("potential_impact"):
        lines.append(f"NLP Potential Impact: {row['potential_impact']}")
    if row.get("affected_technology"):
        lines.append(f"NLP Affected Technology: {row['affected_technology']}")

    lines.append(f"Reference URL: {ref_url}")
    lines.append(f"Collected At: {row.get('collected_at') or 'Unknown'}")

    return Document(
        page_content="\n".join(lines),
        metadata={
            "cve_id": cve_id,
            "source": source,
            "reference_url": ref_url,
            "cvss_severity": row.get("cvss_severity") or "UNSCORED",
            "is_known_exploited": int(row.get("is_known_exploited") or 0),
        },
    )


def embed_batch_with_retry(vector_store, batch, embeddings, max_retries=3):
    """
    Add one batch of documents to FAISS, retrying cleanly if Gemini returns
    a free-tier 429 rate-limit error.
    """
    for attempt in range(1, max_retries + 1):
        try:
            if vector_store is None:
                return FAISS.from_documents(batch, embeddings)
            vector_store.add_documents(batch)
            return vector_store
        except Exception as err:
            msg = str(err)
            if ("429" in msg or "RESOURCE_EXHAUSTED" in msg) and attempt < max_retries:
                wait_time = 65
                print(f"  Rate limit reached (attempt {attempt}/{max_retries}). Waiting {wait_time}s before retrying...")
                time.sleep(wait_time)
            else:
                raise


def build_faiss_index(batch_size=40, pause_seconds=35):
    """
    Embed all collected vulnerabilities in small batches (respecting Gemini's
    free-tier 100 requests/minute limit) and save the FAISS index locally.
    """
    print("=" * 70)
    print("PHASE 7: BUILDING FAISS VECTOR INDEX")
    print("=" * 70)

    embeddings = get_embedding_model()
    if embeddings is None:
        return False

    df = load_enriched_vulnerabilities()
    if df.empty:
        print("No vulnerabilities found in SQLite. Run `python main.py` first.")
        return False

    documents = [row_to_document(row) for row in df.to_dict(orient="records")]
    total_docs = len(documents)
    total_batches = (total_docs + batch_size - 1) // batch_size

    print(f"Creating embeddings for {total_docs} vulnerability record(s) in {total_batches} batch(es)...")
    print("(Small pauses between batches keep us safely under Gemini's 100 req/min free-tier limit.)")

    vector_store = None
    try:
        for batch_idx in range(total_batches):
            start = batch_idx * batch_size
            end = min(start + batch_size, total_docs)
            batch = documents[start:end]

            print(f"  Batch {batch_idx + 1}/{total_batches}: embedding records {start + 1}-{end}...")
            vector_store = embed_batch_with_retry(vector_store, batch, embeddings)

            # Pause between batches so we stay safely under free-tier quota
            if batch_idx + 1 < total_batches:
                print(f"  Waiting {pause_seconds}s for rate-limit window...")
                time.sleep(pause_seconds)

        FAISS_INDEX_DIR.mkdir(parents=True, exist_ok=True)
        vector_store.save_local(str(FAISS_INDEX_DIR))
        print(f"\nSaved FAISS index successfully to: {FAISS_INDEX_DIR}")
        return True
    except Exception as err:
        print(f"ERROR building FAISS index: {err}")
        print("Check your GEMINI_API_KEY, GEMINI_EMBEDDING_MODEL, and internet connection.")
        return False


if __name__ == "__main__":
    build_faiss_index()
