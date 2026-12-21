"""
Phase 2: SQLite Database Storage

Why SQLite?
- Built right into Python (no server to install or run).
- Stores all collected threat intelligence in a single file: data/threat_intel.db.
- Uses PRIMARY KEY / UNIQUE rules so re-running collectors updates records
  instead of creating duplicates.
"""

import sqlite3
from datetime import datetime, timezone

from utils.config import DATA_DIR, DB_PATH


def get_connection():
    """Open a connection to the SQLite database (creates folder & file if missing)."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(DB_PATH)
    # Lets us read rows like dictionaries (e.g. row["cve_id"])
    conn.row_factory = sqlite3.Row
    return conn


def init_database():
    """Create the database tables if they do not already exist."""
    conn = get_connection()
    cursor = conn.cursor()

    # Main merged table: one row per unique CVE ID
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS vulnerabilities (
            cve_id TEXT PRIMARY KEY,
            source TEXT,
            published TEXT,
            last_modified TEXT,
            description TEXT,
            cvss_score REAL,
            cvss_severity TEXT,
            cvss_version TEXT,
            attack_vector TEXT,
            cwe_id TEXT,
            vendor TEXT,
            product TEXT,
            reference_url TEXT,
            is_known_exploited INTEGER DEFAULT 0,
            cisa_date_added TEXT,
            cisa_due_date TEXT,
            cisa_required_action TEXT,
            cisa_ransomware_use TEXT,
            epss_score REAL,
            epss_percentile REAL,
            epss_date TEXT,
            collected_at TEXT,
            updated_at TEXT
        )
    """)

    # Separate table for URLhaus malicious URL indicators
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS malicious_urls (
            url_id TEXT PRIMARY KEY,
            url TEXT,
            host TEXT,
            url_status TEXT,
            threat TEXT,
            tags TEXT,
            date_added TEXT,
            source TEXT,
            collected_at TEXT
        )
    """)

    # Log table to track every collection run (good auditing habit)
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS collection_logs (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            source TEXT,
            records_fetched INTEGER,
            records_saved INTEGER,
            status TEXT,
            message TEXT,
            run_at TEXT
        )
    """)

    conn.commit()
    conn.close()


def save_vulnerabilities(records):
    """
    Insert new CVE records or update existing ones if the CVE ID already exists.
    Returns the number of records saved.
    """
    if not records:
        return 0

    now = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.000Z")
    conn = get_connection()
    cursor = conn.cursor()

    sql = """
        INSERT INTO vulnerabilities (
            cve_id, source, published, last_modified, description,
            cvss_score, cvss_severity, cvss_version, attack_vector,
            cwe_id, vendor, product, reference_url,
            is_known_exploited, cisa_date_added, cisa_due_date,
            cisa_required_action, cisa_ransomware_use,
            epss_score, epss_percentile, epss_date,
            collected_at, updated_at
        ) VALUES (
            ?, ?, ?, ?, ?,
            ?, ?, ?, ?,
            ?, ?, ?, ?,
            ?, ?, ?,
            ?, ?,
            ?, ?, ?,
            ?, ?
        )
        ON CONFLICT(cve_id) DO UPDATE SET
            source = excluded.source,
            last_modified = excluded.last_modified,
            description = COALESCE(excluded.description, vulnerabilities.description),
            cvss_score = COALESCE(excluded.cvss_score, vulnerabilities.cvss_score),
            cvss_severity = CASE
                WHEN excluded.cvss_severity != 'UNSCORED' THEN excluded.cvss_severity
                ELSE vulnerabilities.cvss_severity
            END,
            cvss_version = CASE
                WHEN excluded.cvss_version != 'NONE' THEN excluded.cvss_version
                ELSE vulnerabilities.cvss_version
            END,
            attack_vector = COALESCE(excluded.attack_vector, vulnerabilities.attack_vector),
            cwe_id = COALESCE(excluded.cwe_id, vulnerabilities.cwe_id),
            vendor = COALESCE(excluded.vendor, vulnerabilities.vendor),
            product = COALESCE(excluded.product, vulnerabilities.product),
            reference_url = COALESCE(excluded.reference_url, vulnerabilities.reference_url),
            is_known_exploited = MAX(vulnerabilities.is_known_exploited, excluded.is_known_exploited),
            cisa_date_added = COALESCE(excluded.cisa_date_added, vulnerabilities.cisa_date_added),
            cisa_due_date = COALESCE(excluded.cisa_due_date, vulnerabilities.cisa_due_date),
            cisa_required_action = COALESCE(excluded.cisa_required_action, vulnerabilities.cisa_required_action),
            cisa_ransomware_use = COALESCE(excluded.cisa_ransomware_use, vulnerabilities.cisa_ransomware_use),
            epss_score = COALESCE(excluded.epss_score, vulnerabilities.epss_score),
            epss_percentile = COALESCE(excluded.epss_percentile, vulnerabilities.epss_percentile),
            epss_date = COALESCE(excluded.epss_date, vulnerabilities.epss_date),
            updated_at = excluded.updated_at
    """

    rows = []
    for rec in records:
        rows.append((
            rec.get("cve_id"),
            rec.get("source"),
            rec.get("published"),
            rec.get("last_modified"),
            rec.get("description"),
            rec.get("cvss_score"),
            rec.get("cvss_severity"),
            rec.get("cvss_version"),
            rec.get("attack_vector"),
            rec.get("cwe_id"),
            rec.get("vendor"),
            rec.get("product"),
            rec.get("reference_url"),
            int(rec.get("is_known_exploited") or 0),
            rec.get("cisa_date_added"),
            rec.get("cisa_due_date"),
            rec.get("cisa_required_action"),
            rec.get("cisa_ransomware_use"),
            rec.get("epss_score"),
            rec.get("epss_percentile"),
            rec.get("epss_date"),
            rec.get("collected_at", now),
            now,
        ))

    cursor.executemany(sql, rows)
    conn.commit()
    conn.close()
    return len(rows)


def save_malicious_urls(records):
    """Insert or update URLhaus malicious URL indicators without duplicates."""
    if not records:
        return 0

    conn = get_connection()
    cursor = conn.cursor()

    sql = """
        INSERT INTO malicious_urls (
            url_id, url, host, url_status, threat,
            tags, date_added, source, collected_at
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
        ON CONFLICT(url_id) DO UPDATE SET
            url_status = excluded.url_status,
            threat = excluded.threat,
            tags = excluded.tags,
            collected_at = excluded.collected_at
    """

    rows = [
        (
            rec.get("url_id"),
            rec.get("url"),
            rec.get("host"),
            rec.get("url_status"),
            rec.get("threat"),
            rec.get("tags"),
            rec.get("date_added"),
            rec.get("source"),
            rec.get("collected_at"),
        )
        for rec in records
    ]

    cursor.executemany(sql, rows)
    conn.commit()
    conn.close()
    return len(rows)


def log_collection_run(source, records_fetched, records_saved, status, message=""):
    """Save a simple audit record describing one API collection attempt."""
    now = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.000Z")
    conn = get_connection()
    cursor = conn.cursor()
    cursor.execute(
        """
        INSERT INTO collection_logs (source, records_fetched, records_saved, status, message, run_at)
        VALUES (?, ?, ?, ?, ?, ?)
        """,
        (source, records_fetched, records_saved, status, message, now),
    )
    conn.commit()
    conn.close()


def get_table_counts():
    """Return how many records are currently stored in each table."""
    conn = get_connection()
    cursor = conn.cursor()

    cursor.execute("SELECT COUNT(*) FROM vulnerabilities")
    vuln_count = cursor.fetchone()[0]

    cursor.execute("SELECT COUNT(*) FROM vulnerabilities WHERE is_known_exploited = 1")
    kev_count = cursor.fetchone()[0]

    cursor.execute("SELECT COUNT(*) FROM malicious_urls")
    url_count = cursor.fetchone()[0]

    conn.close()
    return {
        "vulnerabilities": vuln_count,
        "known_exploited": kev_count,
        "malicious_urls": url_count,
    }


if __name__ == "__main__":
    init_database()
    print(f"Database ready at: {DB_PATH}")
    print("Current row counts:", get_table_counts())
