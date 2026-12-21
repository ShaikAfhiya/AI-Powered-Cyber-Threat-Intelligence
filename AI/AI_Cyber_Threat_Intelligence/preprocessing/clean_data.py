"""
Phase 2: Data Cleaning & Standardization

Each public API uses slightly different field names and structures.
These simple functions clean raw records from NVD, CISA KEV, EPSS, and URLhaus
into consistent dictionaries ready for merging and SQLite storage.
"""

from datetime import datetime, timezone


def utc_now():
    """Return current UTC timestamp as an ISO-8601 string."""
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.000Z")


def normalize_cve_id(cve_id):
    """Ensure every CVE ID is uppercase with no extra spaces."""
    if not cve_id:
        return None
    return str(cve_id).strip().upper()


def extract_cwe_id(weaknesses_list):
    """Pull the first CWE weakness ID (e.g. 'CWE-79') from an NVD record."""
    for weakness in weaknesses_list:
        for desc in weakness.get("description", []):
            value = desc.get("value", "")
            if value.startswith("CWE-"):
                return value
    return None


def extract_vendor_and_product(configurations_list):
    """
    Pull the first affected vendor and product from NVD's CPE string.
    Example CPE: 'cpe:2.3:a:apache:log4j:2.14.1:*:*:*:*:*:*:*'
                 index 3 = vendor ('apache'), index 4 = product ('log4j')
    """
    for config in configurations_list:
        for node in config.get("nodes", []):
            for match in node.get("cpeMatch", []):
                criteria = match.get("criteria", "")
                parts = criteria.split(":")
                if len(parts) >= 5:
                    vendor = parts[3] if parts[3] not in ("*", "-") else None
                    product = parts[4] if parts[4] not in ("*", "-") else None
                    if vendor or product:
                        return vendor, product
    return None, None


def extract_cvss_details(metrics_dict):
    """Safely extract CVSS score, severity, version, and attack vector."""
    for metric_key in ("cvssMetricV31", "cvssMetricV30", "cvssMetricV2"):
        metric_list = metrics_dict.get(metric_key, [])
        if metric_list:
            first_metric = metric_list[0]
            cvss_data = first_metric.get("cvssData", {})
            score = cvss_data.get("baseScore")
            severity = cvss_data.get("baseSeverity") or first_metric.get("baseSeverity") or "UNSCORED"
            attack_vector = cvss_data.get("attackVector") or cvss_data.get("accessVector")
            return score, severity.upper(), metric_key, attack_vector
    return None, "UNSCORED", "NONE", None


def extract_english_description(descriptions_list):
    """Find the English description text."""
    for item in descriptions_list:
        if item.get("lang") == "en":
            return item.get("value", "").strip()
    return None


def clean_nvd_records(raw_nvd_json):
    """Convert raw NVD JSON response into a list of clean CVE dictionaries."""
    if not raw_nvd_json:
        return []

    collected_at = utc_now()
    cleaned = []
    seen_ids = set()

    for item in raw_nvd_json.get("vulnerabilities", []):
        cve = item.get("cve", {})
        cve_id = normalize_cve_id(cve.get("id"))
        if not cve_id or cve_id in seen_ids:
            continue
        seen_ids.add(cve_id)

        score, severity, version, attack_vector = extract_cvss_details(cve.get("metrics", {}))
        vendor, product = extract_vendor_and_product(cve.get("configurations", []))
        references = cve.get("references", [])
        ref_url = references[0].get("url") if references else f"https://nvd.nist.gov/vuln/detail/{cve_id}"

        cleaned.append({
            "cve_id": cve_id,
            "source": "NVD",
            "published": cve.get("published"),
            "last_modified": cve.get("lastModified"),
            "description": extract_english_description(cve.get("descriptions", [])),
            "cvss_score": float(score) if score is not None else None,
            "cvss_severity": severity,
            "cvss_version": version,
            "attack_vector": attack_vector,
            "cwe_id": extract_cwe_id(cve.get("weaknesses", [])),
            "vendor": vendor,
            "product": product,
            "reference_url": ref_url,
            "is_known_exploited": 0,
            "collected_at": collected_at,
        })

    return cleaned


def clean_cisa_records(raw_cisa_json, max_records=None):
    """Convert raw CISA KEV JSON response into a list of clean CVE dictionaries."""
    if not raw_cisa_json:
        return []

    collected_at = utc_now()
    cleaned = []
    seen_ids = set()

    items = raw_cisa_json.get("vulnerabilities", [])
    # Keep most recently added entries first
    items = sorted(items, key=lambda x: x.get("dateAdded", ""), reverse=True)
    if max_records:
        items = items[:max_records]

    for item in items:
        cve_id = normalize_cve_id(item.get("cveID"))
        if not cve_id or cve_id in seen_ids:
            continue
        seen_ids.add(cve_id)

        cwes = item.get("cwes", [])
        cwe_id = cwes[0] if cwes else None

        cleaned.append({
            "cve_id": cve_id,
            "source": "CISA_KEV",
            "published": item.get("dateAdded"),
            "last_modified": item.get("dateAdded"),
            "description": item.get("shortDescription"),
            "cvss_score": None,
            "cvss_severity": "UNSCORED",
            "cvss_version": "NONE",
            "attack_vector": None,
            "cwe_id": cwe_id,
            "vendor": item.get("vendorProject"),
            "product": item.get("product"),
            "reference_url": f"https://www.cisa.gov/known-exploited-vulnerabilities-catalog",
            "is_known_exploited": 1,
            "cisa_date_added": item.get("dateAdded"),
            "cisa_due_date": item.get("dueDate"),
            "cisa_required_action": item.get("requiredAction"),
            "cisa_ransomware_use": item.get("knownRansomwareCampaignUse"),
            "collected_at": collected_at,
        })

    return cleaned


def clean_epss_records(raw_epss_list):
    """Convert raw EPSS API records into clean score dictionaries."""
    cleaned = []
    seen_ids = set()

    for item in raw_epss_list:
        cve_id = normalize_cve_id(item.get("cve"))
        if not cve_id or cve_id in seen_ids:
            continue
        seen_ids.add(cve_id)

        try:
            epss_score = float(item["epss"]) if item.get("epss") is not None else None
        except (ValueError, TypeError):
            epss_score = None

        try:
            epss_percentile = float(item["percentile"]) if item.get("percentile") is not None else None
        except (ValueError, TypeError):
            epss_percentile = None

        cleaned.append({
            "cve_id": cve_id,
            "epss_score": epss_score,
            "epss_percentile": epss_percentile,
            "epss_date": item.get("date"),
        })

    return cleaned


def clean_urlhaus_records(raw_urlhaus_list):
    """Convert raw URLhaus records into clean malicious URL indicator dictionaries."""
    collected_at = utc_now()
    cleaned = []
    seen_ids = set()

    for item in raw_urlhaus_list:
        url_id = str(item.get("id", "")).strip()
        if not url_id or url_id in seen_ids:
            continue
        seen_ids.add(url_id)

        tags_raw = item.get("tags")
        tags_text = ", ".join(tags_raw) if isinstance(tags_raw, list) else None

        cleaned.append({
            "url_id": url_id,
            "url": item.get("url"),
            "host": item.get("host"),
            "url_status": item.get("url_status"),
            "threat": item.get("threat"),
            "tags": tags_text,
            "date_added": item.get("date_added"),
            "source": "URLhaus",
            "collected_at": collected_at,
        })

    return cleaned
