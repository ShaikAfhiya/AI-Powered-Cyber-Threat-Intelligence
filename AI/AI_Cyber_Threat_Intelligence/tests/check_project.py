"""
Phase 11: Simple Offline Health & Deduplication Check

Checks:
1. Every Python file compiles cleanly with zero syntax errors.
2. SQLite upsert logic prevents duplicate CVE records.
3. Cleaning & merging logic works properly on a tiny synthetic test fixture
   (NOTE: used ONLY to test code logic offline — NOT saved to your real DB!).

Run from the project root folder:
    python -m tests.check_project
"""

import py_compile
import sqlite3
from pathlib import Path

from preprocessing.clean_data import clean_epss_records, normalize_cve_id
from preprocessing.merge_data import merge_vulnerability_sources
from utils.config import BASE_DIR


def check_syntax():
    """Verify every .py file in the project compiles without syntax errors."""
    py_files = [
        p for p in BASE_DIR.rglob("*.py")
        if "venv" not in p.parts and "__pycache__" not in p.parts
    ]
    failed = []
    for path in sorted(py_files):
        try:
            py_compile.compile(str(path), doraise=True)
        except py_compile.PyCompileError as err:
            failed.append((path, str(err)))

    print(f"[Syntax Check] Checked {len(py_files)} Python file(s).")
    if failed:
        for path, msg in failed:
            print(f"  FAIL: {path} -> {msg}")
        return False

    print("  PASS: All Python files have valid syntax.")
    return True


def check_cleaning_and_merging():
    """Verify CVE normalization, EPSS cleaning, and merge deduplication."""
    assert normalize_cve_id(" cve-2024-0001 ") == "CVE-2024-0001"

    sample_nvd = [{
        "cve_id": "CVE-2024-0001",
        "source": "NVD",
        "published": "2024-01-01T00:00:00.000Z",
        "last_modified": "2024-01-02T00:00:00.000Z",
        "description": "Test description for unit check only.",
        "cvss_score": 8.1,
        "cvss_severity": "HIGH",
        "cvss_version": "cvssMetricV31",
        "attack_vector": "NETWORK",
        "cwe_id": "CWE-79",
        "vendor": "example",
        "product": "app",
        "reference_url": "https://nvd.nist.gov/vuln/detail/CVE-2024-0001",
        "is_known_exploited": 0,
        "collected_at": "2024-01-03T00:00:00.000Z",
    }]
    sample_cisa = [{
        "cve_id": "CVE-2024-0001",
        "source": "CISA_KEV",
        "is_known_exploited": 1,
        "cisa_date_added": "2024-01-02",
        "cisa_due_date": "2024-01-23",
        "cisa_required_action": "Apply vendor update.",
        "cisa_ransomware_use": "Unknown",
    }]
    sample_epss = clean_epss_records([
        {"cve": "cve-2024-0001", "epss": "0.55", "percentile": "0.97", "date": "2024-01-03"},
        {"cve": "CVE-2024-0001", "epss": "0.55", "percentile": "0.97", "date": "2024-01-03"},
    ])
    assert len(sample_epss) == 1, "Duplicate EPSS entry was not removed!"

    merged = merge_vulnerability_sources(sample_nvd, sample_cisa, sample_epss)
    assert len(merged) == 1, "Merge produced duplicate CVE rows!"
    assert merged[0]["is_known_exploited"] == 1
    assert merged[0]["source"] == "NVD+CISA_KEV+EPSS"
    assert merged[0]["epss_score"] == 0.55
    print("[Merge Check] PASS: Normalization, deduplication, and merging work properly.")
    return True


def check_sqlite_upsert():
    """Confirm SQLite PRIMARY KEY upsert avoids duplicates using an in-memory DB."""
    conn = sqlite3.connect(":memory:")
    conn.execute("CREATE TABLE vulns (cve_id TEXT PRIMARY KEY, score REAL)")
    conn.execute("INSERT INTO vulns VALUES (?, ?) ON CONFLICT(cve_id) DO UPDATE SET score=excluded.score", ("CVE-2024-0001", 7.0))
    conn.execute("INSERT INTO vulns VALUES (?, ?) ON CONFLICT(cve_id) DO UPDATE SET score=excluded.score", ("CVE-2024-0001", 9.0))
    count, score = conn.execute("SELECT COUNT(*), MAX(score) FROM vulns").fetchone()
    conn.close()
    assert count == 1 and score == 9.0
    print("[SQLite Upsert Check] PASS: Duplicate CVE ID updates cleanly instead of doubling.")
    return True


if __name__ == "__main__":
    print("=" * 70)
    print("AI CYBER THREAT INTELLIGENCE — OFFLINE HEALTH CHECK")
    print("=" * 70)
    ok1 = check_syntax()
    ok2 = check_cleaning_and_merging()
    ok3 = check_sqlite_upsert()

    if ok1 and ok2 and ok3:
        print("\nALL OFFLINE CHECKS PASSED!")
    else:
        print("\nOne or more checks failed. Review the output above.")
