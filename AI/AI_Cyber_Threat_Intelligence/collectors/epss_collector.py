"""
Phase 2: FIRST EPSS (Exploit Prediction Scoring System) Collector

Why EPSS?
- CVSS tells us how severe a vulnerability COULD be.
- EPSS estimates the PROBABILITY (0 to 1) that it will be exploited in the
  next 30 days, plus a percentile showing how it compares to all other CVEs.
- No API key is required.
"""

import requests

from utils.config import EPSS_API_URL


def chunk_cve_ids(cve_ids, batch_size=50):
    """
    Split a long list of CVE IDs into smaller batches.
    FIRST API limits the `cve` query string to 2,000 characters, so sending
    50 CVEs per request stays safely under the limit.
    """
    clean_ids = [cve.strip().upper() for cve in cve_ids if cve and cve.strip()]
    for start in range(0, len(clean_ids), batch_size):
        yield clean_ids[start : start + batch_size]


def fetch_epss_scores(cve_ids, batch_size=50):
    """
    Fetch EPSS scores for a list of CVE IDs.
    Returns a list of raw EPSS record dictionaries.
    """
    if not cve_ids:
        print("No CVE IDs provided for EPSS lookup.")
        return []

    print(f"Fetching EPSS scores for {len(cve_ids)} CVE ID(s)...")
    all_records = []

    for batch_number, batch in enumerate(chunk_cve_ids(cve_ids, batch_size), start=1):
        params = {"cve": ",".join(batch)}

        try:
            response = requests.get(EPSS_API_URL, params=params, timeout=30)
            response.raise_for_status()
            payload = response.json()
            records = payload.get("data", [])
            all_records.extend(records)
            print(f"  Batch {batch_number}: received {len(records)} EPSS score(s).")

        except requests.exceptions.Timeout:
            print(f"ERROR (EPSS batch {batch_number}): Request timed out.")
        except requests.exceptions.ConnectionError:
            print(f"ERROR (EPSS batch {batch_number}): Connection failed.")
        except requests.exceptions.HTTPError as err:
            print(f"ERROR (EPSS batch {batch_number} HTTP): {err}")
        except ValueError:
            print(f"ERROR (EPSS batch {batch_number}): Invalid JSON returned.")

    print(f"EPSS fetch complete! Total records received: {len(all_records)}")
    return all_records


if __name__ == "__main__":
    # Quick test with two famous historical CVEs
    test_ids = ["CVE-2021-44228", "CVE-2023-34362"]
    scores = fetch_epss_scores(test_ids)
    for row in scores:
        print(
            f"- {row.get('cve')} | EPSS: {row.get('epss')} "
            f"| Percentile: {row.get('percentile')} | Date: {row.get('date')}"
        )
