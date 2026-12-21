"""
Phase 5: Deep Learning & NLP Analysis of Vulnerability Descriptions

Approach (Beginner-Friendly, Two Layers):
1. Fast Rule-Based Cybersecurity NLP (always works, zero extra downloads):
   Extracts attack type, weakness hint, potential impact, attack vector,
   and affected technology from each vulnerability description.
2. Optional Pretrained Transformer NER (PyTorch + Hugging Face `dslim/bert-base-NER`):
   Run with `--use-transformer` after installing `torch` and `transformers`
   to extract named entities (organizations/software names) from raw descriptions.

Results are stored in a SEPARATE SQLite table (`nlp_analysis`) so official
collected records in `vulnerabilities` remain unchanged.

Run from the project root folder:
    python -m deep_learning.nlp_analysis
    python -m deep_learning.nlp_analysis --use-transformer --limit 25
"""

import argparse
import re
from datetime import datetime, timezone

import pandas as pd

from database.db import get_connection
from utils.config import DB_PATH

# Simple keyword maps for beginner-friendly, transparent cybersecurity extraction
ATTACK_TYPE_PATTERNS = {
    "Remote Code Execution (RCE)": ["remote code execution", "arbitrary code execution", "execute arbitrary code", "command injection"],
    "SQL Injection": ["sql injection", "sqli"],
    "Cross-Site Scripting (XSS)": ["cross-site scripting", "xss"],
    "Privilege Escalation": ["privilege escalation", "escalate privileges", "elevation of privilege"],
    "Buffer Overflow / Memory Corruption": ["buffer overflow", "heap-based", "stack-based", "use-after-free", "out-of-bounds"],
    "Denial of Service (DoS)": ["denial of service", "dos", "infinite loop", "crash the service", "resource exhaustion"],
    "Authentication Bypass": ["authentication bypass", "bypass authentication", "improper authentication", "missing authentication"],
    "Path Traversal": ["path traversal", "directory traversal", "../"],
    "SSRF": ["server-side request forgery", "ssrf"],
    "Information Disclosure": ["information disclosure", "sensitive information", "expose sensitive", "leak"],
}

IMPACT_PATTERNS = {
    "Code Execution": ["execute arbitrary code", "arbitrary code", "command execution", "remote code execution"],
    "Unauthorized Access": ["unauthorized access", "bypass authentication", "gain access", "take over"],
    "Data Exposure": ["sensitive information", "disclose", "information disclosure", "read arbitrary files", "credentials"],
    "Service Disruption": ["denial of service", "crash", "hang", "unavailable", "resource exhaustion"],
    "Privilege Gain": ["elevated privileges", "root privileges", "admin privileges", "privilege escalation"],
}

VECTOR_PATTERNS = {
    "Network / Remote": ["remote attacker", "remotely", "unauthenticated remote", "via a crafted http", "network access"],
    "Local": ["local attacker", "local user", "local access", "locally"],
    "Adjacent Network": ["adjacent network", "same network", "bluetooth", "wi-fi"],
    "User Interaction": ["phishing", "click a link", "open a crafted file", "visit a malicious"],
}

WEAKNESS_HINTS = {
    "improper input validation": "Improper Input Validation",
    "missing authentication": "Missing Authentication",
    "improper access control": "Improper Access Control",
    "insufficient authorization": "Insufficient Authorization",
    "null pointer dereference": "NULL Pointer Dereference",
    "integer overflow": "Integer Overflow",
    "deserialization": "Insecure Deserialization",
    "hard-coded": "Hard-coded Credentials",
    "cross-site request forgery": "CSRF",
}


def init_nlp_table():
    """Create the `nlp_analysis` SQLite table if it does not exist."""
    conn = get_connection()
    cursor = conn.cursor()
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS nlp_analysis (
            cve_id TEXT PRIMARY KEY,
            attack_type TEXT,
            weakness_hint TEXT,
            potential_impact TEXT,
            nlp_attack_vector TEXT,
            affected_technology TEXT,
            transformer_entities TEXT,
            analysis_method TEXT,
            analyzed_at TEXT
        )
    """)
    conn.commit()
    conn.close()


def match_labels(text_lower, pattern_dict, default_label="Not Clearly Stated"):
    """Return comma-separated labels whose keywords appear in the description."""
    matched = []
    for label, keywords in pattern_dict.items():
        if any(keyword in text_lower for keyword in keywords):
            matched.append(label)
    return ", ".join(matched) if matched else default_label


def extract_technology_hint(description, vendor, product):
    """Combine known vendor/product with simple software-name clues from description."""
    parts = []
    if vendor:
        parts.append(str(vendor))
    if product and str(product).lower() != str(vendor or "").lower():
        parts.append(str(product))

    if parts:
        return " / ".join(parts)

    # Fallback: pick first simple capitalized product-like phrase if present
    if description:
        matches = re.findall(r"\b[A-Z][A-Za-z0-9\-\._]+(?:\s+[A-Z][A-Za-z0-9\-\._]+)?\b", description)
        stop_words = {"The", "This", "An", "A", "In", "When", "Before", "Through", "Versions", "Attackers"}
        filtered = [m for m in matches if m.split()[0] not in stop_words]
        if filtered:
            return ", ".join(dict.fromkeys(filtered[:3]))

    return "Not Specified"


def load_transformer_ner_pipeline():
    """
    Load a compact pretrained Hugging Face NER model using PyTorch.
    Downloads `dslim/bert-base-NER` (~430 MB) the first time it is used.
    """
    try:
        from transformers import pipeline
    except ImportError:
        print("Transformer libraries are not installed.")
        print("Install them with: pip install torch transformers")
        return None

    print("Loading pretrained Hugging Face NER model (dslim/bert-base-NER)...")
    try:
        return pipeline(
            "ner",
            model="dslim/bert-base-NER",
            aggregation_strategy="simple",
        )
    except Exception as err:
        print(f"Could not load transformer model: {err}")
        return None


def extract_entities_with_transformer(description, ner_pipeline):
    """Run pretrained BERT NER on one vulnerability description."""
    if not ner_pipeline or not description:
        return None

    # Truncate long descriptions so CPU inference stays fast
    short_text = description[:800]
    try:
        raw_entities = ner_pipeline(short_text)
        useful = []
        for ent in raw_entities:
            word = ent.get("word", "").strip()
            group = ent.get("entity_group", "ENT")
            if group in ("ORG", "MISC") and len(word) > 1:
                useful.append(f"{word} ({group})")
        # Remove duplicates while keeping order
        unique = list(dict.fromkeys(useful))
        return ", ".join(unique[:8]) if unique else "None detected"
    except Exception:
        return "Extraction error"


def analyze_single_description(row, ner_pipeline=None):
    """Extract structured cybersecurity intelligence from one vulnerability row."""
    description = row.get("description") or ""
    text_lower = description.lower()

    attack_type = match_labels(text_lower, ATTACK_TYPE_PATTERNS, "General / Unspecified")
    potential_impact = match_labels(text_lower, IMPACT_PATTERNS, "Unspecified Impact")
    nlp_attack_vector = match_labels(
        text_lower,
        VECTOR_PATTERNS,
        row.get("attack_vector") or "Not Specified",
    )

    weakness_hint = row.get("cwe_id") or match_labels(text_lower, WEAKNESS_HINTS, "Not Specified")
    affected_tech = extract_technology_hint(description, row.get("vendor"), row.get("product"))

    transformer_entities = None
    analysis_method = "rule_based_nlp"
    if ner_pipeline is not None:
        transformer_entities = extract_entities_with_transformer(description, ner_pipeline)
        analysis_method = "rule_based+bert_ner"

    now = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.000Z")
    return (
        row["cve_id"],
        attack_type,
        weakness_hint,
        potential_impact,
        nlp_attack_vector,
        affected_tech,
        transformer_entities,
        analysis_method,
        now,
    )


def save_nlp_results(rows):
    """Upsert NLP analysis results into SQLite without touching official records."""
    if not rows:
        return 0

    conn = get_connection()
    cursor = conn.cursor()
    cursor.executemany(
        """
        INSERT INTO nlp_analysis (
            cve_id, attack_type, weakness_hint, potential_impact,
            nlp_attack_vector, affected_technology, transformer_entities,
            analysis_method, analyzed_at
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
        ON CONFLICT(cve_id) DO UPDATE SET
            attack_type = excluded.attack_type,
            weakness_hint = excluded.weakness_hint,
            potential_impact = excluded.potential_impact,
            nlp_attack_vector = excluded.nlp_attack_vector,
            affected_technology = excluded.affected_technology,
            transformer_entities = COALESCE(excluded.transformer_entities, nlp_analysis.transformer_entities),
            analysis_method = excluded.analysis_method,
            analyzed_at = excluded.analyzed_at
        """,
        rows,
    )
    conn.commit()
    conn.close()
    return len(rows)


def run_nlp_analysis(use_transformer=False, limit=None):
    """Analyze vulnerabilities in SQLite and store structured NLP insights."""
    if not DB_PATH.exists():
        print(f"Database not found at: {DB_PATH}. Run `python main.py` first.")
        return

    init_nlp_table()

    conn = get_connection()
    df = pd.read_sql_query(
        "SELECT cve_id, description, attack_vector, cwe_id, vendor, product FROM vulnerabilities",
        conn,
    )
    conn.close()

    if df.empty:
        print("No vulnerabilities found in SQLite. Run `python main.py` first.")
        return

    if limit:
        df = df.head(int(limit))

    ner_pipeline = load_transformer_ner_pipeline() if use_transformer else None

    print(f"Analyzing {len(df)} vulnerability description(s)...")
    results = [analyze_single_description(row, ner_pipeline=ner_pipeline) for _, row in df.iterrows()]
    saved = save_nlp_results(results)
    print(f"Saved {saved} NLP analysis record(s) to table `nlp_analysis`.")

    # Show quick readable summary
    summary_df = pd.DataFrame(
        results,
        columns=[
            "cve_id", "attack_type", "weakness_hint", "potential_impact",
            "nlp_attack_vector", "affected_technology", "transformer_entities",
            "analysis_method", "analyzed_at",
        ],
    )
    print("\n--- Top Detected Attack Types ---")
    print(summary_df["attack_type"].value_counts().head(8).to_string())

    print("\n--- Sample Analyzed Records ---")
    cols = ["cve_id", "attack_type", "affected_technology"]
    if ner_pipeline is not None:
        cols.append("transformer_entities")
    print(summary_df[cols].head(5).to_string(index=False))
    print("\nPhase 5 NLP analysis complete!")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Phase 5 NLP Analysis for CVEs")
    parser.add_argument("--use-transformer", action="store_true", help="Enable Hugging Face BERT NER")
    parser.add_argument("--limit", type=int, default=None, help="Limit number of CVEs to analyze")
    args = parser.parse_args()

    run_nlp_analysis(use_transformer=args.use_transformer, limit=args.limit)
