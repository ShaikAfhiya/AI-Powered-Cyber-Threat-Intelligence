"""
Phase 1: First Live API Integration — NIST NVD (CVE 2.0 API)

This beginner-friendly script connects to the official NVD public API,
fetches real, recently published cybersecurity vulnerabilities (CVEs),
extracts the most important fields, and saves a sample JSON file so
you can inspect the raw response in VS Code.
"""

import json
import os
from datetime import datetime, timedelta, timezone

import requests
from dotenv import load_dotenv

# Official NVD CVE 2.0 API endpoint
NVD_API_URL = "https://services.nvd.nist.gov/rest/json/cves/2.0"


def load_nvd_api_key():
    """Load the optional NVD API key from the .env file."""
    load_dotenv()
    api_key = os.getenv("NVD_API_KEY", "").strip()
    return api_key if api_key else None


def build_date_range(days_back=7):
    """
    Create start and end timestamps in NVD's required ISO-8601 UTC format.
    Example: 2026-12-13T13:45:00.000Z
    """
    end_time = datetime.now(timezone.utc)
    start_time = end_time - timedelta(days=days_back)

    date_format = "%Y-%m-%dT%H:%M:%S.000Z"
    return start_time.strftime(date_format), end_time.strftime(date_format)


def fetch_recent_cves(days_back=7, results_per_page=5):
    """
    Fetch recently published CVEs from the NVD 2.0 API.
    Returns the parsed JSON dictionary if successful, or None if an error occurs.
    """
    pub_start, pub_end = build_date_range(days_back=days_back)

    params = {
        "pubStartDate": pub_start,
        "pubEndDate": pub_end,
        "resultsPerPage": results_per_page,
    }

    headers = {}
    api_key = load_nvd_api_key()
    if api_key:
        headers["apiKey"] = api_key
        print("Using NVD API key from .env (higher rate limit).")
    else:
        print("No NVD_API_KEY found. Using public access (5 requests per 30 seconds).")

    print(f"Fetching CVEs published between {pub_start} and {pub_end}...")

    try:
        response = requests.get(
            NVD_API_URL,
            params=params,
            headers=headers,
            timeout=30,
        )
        # Raises an error for HTTP codes like 403, 404, 429, 500, 503
        response.raise_for_status()
        return response.json()

    except requests.exceptions.Timeout:
        print("ERROR: The NVD server took too long to respond. Try again shortly.")
    except requests.exceptions.ConnectionError:
        print("ERROR: Could not connect to NVD. Check your internet connection.")
    except requests.exceptions.HTTPError as err:
        status_code = err.response.status_code if err.response is not None else "Unknown"
        if status_code == 403:
            print("ERROR (403): Access denied. Check if your NVD_API_KEY is valid or wait 30 seconds.")
        elif status_code == 429:
            print("ERROR (429): Rate limit reached. Wait 30 seconds and run again.")
        else:
            print(f"ERROR (HTTP {status_code}): {err}")
    except ValueError:
        print("ERROR: NVD returned invalid JSON data.")

    return None


def get_english_description(descriptions_list):
    """Find and return the English description from NVD's descriptions list."""
    for item in descriptions_list:
        if item.get("lang") == "en":
            return item.get("value", "No description available.")
    return "No English description available."


def get_cvss_info(metrics_dict):
    """
    Safely extract the CVSS score and severity.
    NVD may store scores under v3.1, v3.0, or older v2.
    """
    for metric_key in ("cvssMetricV31", "cvssMetricV30", "cvssMetricV2"):
        metric_list = metrics_dict.get(metric_key, [])
        if metric_list:
            first_metric = metric_list[0]
            cvss_data = first_metric.get("cvssData", {})
            score = cvss_data.get("baseScore")
            severity = cvss_data.get("baseSeverity") or first_metric.get("baseSeverity")
            return score, severity, metric_key

    return None, "UNSCORED", "NONE"


def extract_basic_info(vulnerability_item):
    """Extract clean, beginner-friendly fields from one raw NVD record."""
    cve = vulnerability_item.get("cve", {})
    score, severity, cvss_version = get_cvss_info(cve.get("metrics", {}))
    collected_at = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.000Z")

    return {
        "cve_id": cve.get("id", "UNKNOWN"),
        "source": "NVD",
        "published": cve.get("published", "Unknown"),
        "last_modified": cve.get("lastModified", "Unknown"),
        "cvss_score": score,
        "cvss_severity": severity,
        "cvss_version": cvss_version,
        "description": get_english_description(cve.get("descriptions", [])),
        "collected_at": collected_at,
    }


def save_sample_json(data, filepath="sample_nvd_response.json"):
    """Save the raw JSON response to a file so you can inspect it easily."""
    with open(filepath, "w", encoding="utf-8") as file:
        json.dump(data, file, indent=2)
    print(f"\nSaved raw sample JSON to: {filepath}")


def display_cve_summary(cve_info, index):
    """Print one vulnerability record in a clean, readable format."""
    print("-" * 70)
    print(f"[{index}] CVE ID       : {cve_info['cve_id']}")
    print(f"    Source       : {cve_info['source']}")
    print(f"    Published    : {cve_info['published']}")
    print(f"    Last Modified: {cve_info['last_modified']}")
    print(f"    CVSS Score   : {cve_info['cvss_score']} ({cve_info['cvss_severity']} | {cve_info['cvss_version']})")
    print(f"    Collected At : {cve_info['collected_at']}")
    short_desc = cve_info["description"][:220]
    if len(cve_info["description"]) > 220:
        short_desc += "..."
    print(f"    Description  : {short_desc}")


def main():
    """Run a quick Phase 1 live connection test against the NVD API."""
    print("=== NVD Live API Test (Phase 1) ===")
    data = fetch_recent_cves(days_back=7, results_per_page=5)

    if data is None:
        print("\nPhase 1 test did NOT succeed yet. Read the ERROR message above.")
        return

    total_results = data.get("totalResults", 0)
    vulnerabilities = data.get("vulnerabilities", [])

    print(f"\nConnection successful! NVD found {total_results} total CVEs in this date range.")
    print(f"Displaying the first {len(vulnerabilities)} record(s):")

    if not vulnerabilities:
        print("No CVEs were found in the last 7 days. Try increasing days_back to 14.")
        return

    for index, item in enumerate(vulnerabilities, start=1):
        cve_info = extract_basic_info(item)
        display_cve_summary(cve_info, index)

    save_sample_json(data)
    print("\nPhase 1 test PASSED!")


if __name__ == "__main__":
    main()
