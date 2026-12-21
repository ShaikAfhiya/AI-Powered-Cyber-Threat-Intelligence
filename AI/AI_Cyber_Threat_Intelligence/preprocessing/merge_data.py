"""
Phase 2: Merging Threat Intelligence Sources with Pandas

Combines cleaned records from:
1. NVD (descriptions, CVSS scores, vendor/product, CWE)
2. CISA KEV (known exploited status, due dates, remediation actions)
3. FIRST EPSS (exploitation probability & percentile)

All three share one common key: `cve_id`.
"""

import pandas as pd


def merge_vulnerability_sources(nvd_records, cisa_records, epss_records):
    """
    Merge NVD, CISA KEV, and EPSS records on `cve_id`.
    Returns a list of merged dictionaries ready for SQLite storage.
    """
    # Step 1: Combine NVD and CISA records without losing CVEs unique to either source
    by_cve = {}

    for rec in nvd_records:
        cve_id = rec["cve_id"]
        by_cve[cve_id] = dict(rec)

    for rec in cisa_records:
        cve_id = rec["cve_id"]
        if cve_id in by_cve:
            # Vulnerability exists in BOTH NVD and CISA KEV -> enrich it!
            existing = by_cve[cve_id]
            existing["source"] = "NVD+CISA_KEV"
            existing["is_known_exploited"] = 1
            existing["cisa_date_added"] = rec.get("cisa_date_added")
            existing["cisa_due_date"] = rec.get("cisa_due_date")
            existing["cisa_required_action"] = rec.get("cisa_required_action")
            existing["cisa_ransomware_use"] = rec.get("cisa_ransomware_use")
            # Fill missing metadata from CISA if NVD did not have it
            if not existing.get("vendor"):
                existing["vendor"] = rec.get("vendor")
            if not existing.get("product"):
                existing["product"] = rec.get("product")
            if not existing.get("cwe_id"):
                existing["cwe_id"] = rec.get("cwe_id")
            if not existing.get("description"):
                existing["description"] = rec.get("description")
        else:
            by_cve[cve_id] = dict(rec)

    merged_list = list(by_cve.values())
    if not merged_list:
        return []

    # Step 2: Use Pandas to left-join EPSS scores onto our vulnerability table
    vuln_df = pd.DataFrame(merged_list)

    if epss_records:
        epss_df = pd.DataFrame(epss_records)
        vuln_df = vuln_df.merge(epss_df, on="cve_id", how="left")
        # Mark records that also received an EPSS score
        has_epss = vuln_df["epss_score"].notna()
        vuln_df.loc[has_epss, "source"] = vuln_df.loc[has_epss, "source"] + "+EPSS"
    else:
        vuln_df["epss_score"] = None
        vuln_df["epss_percentile"] = None
        vuln_df["epss_date"] = None

    # Replace Pandas NaN values with Python None so SQLite stores proper NULL values
    vuln_df = vuln_df.astype(object).where(pd.notna(vuln_df), None)

    return vuln_df.to_dict(orient="records")
