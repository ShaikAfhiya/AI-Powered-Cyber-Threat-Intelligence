"""
Phase 2 Runner: Live Data Collection -> Cleaning -> Merging -> SQLite Storage

Run from the project root folder with:
    python main.py
"""

from collectors.nvd_collector import fetch_recent_cves
from collectors.cisa_collector import fetch_cisa_kev
from collectors.epss_collector import fetch_epss_scores
from collectors.urlhaus_collector import fetch_recent_malicious_urls
from database.db import (
    get_table_counts,
    init_database,
    log_collection_run,
    save_malicious_urls,
    save_vulnerabilities,
)
from preprocessing.clean_data import (
    clean_cisa_records,
    clean_epss_records,
    clean_nvd_records,
    clean_urlhaus_records,
)
from preprocessing.merge_data import merge_vulnerability_sources


def run_phase2_pipeline(nvd_days_back=7, nvd_results=100, cisa_limit=100, urlhaus_limit=50):
    """Execute the full Phase 2 data collection and storage pipeline."""
    print("=" * 70)
    print("AI CYBER THREAT INTELLIGENCE - PHASE 2 COLLECTION PIPELINE")
    print("=" * 70)

    # 1. Make sure SQLite tables exist
    init_database()

    # 2. Collect from NVD (recent CVEs)
    print("\n[1/4] NVD Collector")
    raw_nvd = fetch_recent_cves(days_back=nvd_days_back, results_per_page=nvd_results)
    nvd_clean = clean_nvd_records(raw_nvd)
    log_collection_run(
        "NVD",
        len(raw_nvd.get("vulnerabilities", [])) if raw_nvd else 0,
        len(nvd_clean),
        "ok" if raw_nvd else "failed",
        f"days_back={nvd_days_back}",
    )
    print(f"Cleaned NVD records: {len(nvd_clean)}")

    # 3. Collect from CISA KEV (most recent known exploited CVEs)
    print("\n[2/4] CISA KEV Collector")
    raw_cisa = fetch_cisa_kev()
    cisa_clean = clean_cisa_records(raw_cisa, max_records=cisa_limit)
    log_collection_run(
        "CISA_KEV",
        len(raw_cisa.get("vulnerabilities", [])) if raw_cisa else 0,
        len(cisa_clean),
        "ok" if raw_cisa else "failed",
        f"latest_limit={cisa_limit}",
    )
    print(f"Cleaned CISA KEV records: {len(cisa_clean)}")

    # 4. Collect EPSS scores for every CVE we gathered from NVD + CISA
    print("\n[3/4] FIRST EPSS Collector")
    all_cve_ids = sorted(
        {rec["cve_id"] for rec in nvd_clean} | {rec["cve_id"] for rec in cisa_clean}
    )
    raw_epss = fetch_epss_scores(all_cve_ids)
    epss_clean = clean_epss_records(raw_epss)
    log_collection_run(
        "EPSS",
        len(raw_epss),
        len(epss_clean),
        "ok" if epss_clean else "empty_or_failed",
        f"queried={len(all_cve_ids)}",
    )
    print(f"Cleaned EPSS records: {len(epss_clean)}")

    # 5. Merge NVD + CISA + EPSS and save to SQLite
    merged_records = merge_vulnerability_sources(nvd_clean, cisa_clean, epss_clean)
    saved_vulns = save_vulnerabilities(merged_records)
    print(f"\nMerged and saved {saved_vulns} unique vulnerability record(s) to SQLite.")

    # 6. Collect URLhaus malicious URLs (optional if Auth-Key not configured yet)
    print("\n[4/4] URLhaus Collector")
    raw_urls = fetch_recent_malicious_urls(limit=urlhaus_limit)
    urls_clean = clean_urlhaus_records(raw_urls)
    saved_urls = save_malicious_urls(urls_clean)
    log_collection_run(
        "URLhaus",
        len(raw_urls),
        saved_urls,
        "ok" if saved_urls else "skipped_or_failed",
        f"limit={urlhaus_limit}",
    )

    # 7. Show final summary
    counts = get_table_counts()
    print("\n" + "=" * 70)
    print("DATABASE SUMMARY (data/threat_intel.db)")
    print("=" * 70)
    print(f"Total unique vulnerabilities : {counts['vulnerabilities']}")
    print(f"Known exploited (CISA KEV)   : {counts['known_exploited']}")
    print(f"Malicious URLs (URLhaus)     : {counts['malicious_urls']}")
    print("=" * 70)
    print("Phase 2 pipeline finished!")


if __name__ == "__main__":
    run_phase2_pipeline()
