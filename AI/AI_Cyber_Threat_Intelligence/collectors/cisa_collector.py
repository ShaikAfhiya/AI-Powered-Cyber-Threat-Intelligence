"""
Phase 2: CISA Known Exploited Vulnerabilities (KEV) Collector

Why CISA KEV?
- NVD tells us a vulnerability exists.
- CISA KEV tells us it has ACTUALLY been exploited in real-world attacks
  and gives the official remediation action and due date.
- No API key is required for this official public JSON feed.
"""

import requests

from utils.config import CISA_KEV_URL


def fetch_cisa_kev():
    """
    Download the latest CISA KEV JSON catalog.
    Returns the full JSON dictionary on success, or None if an error occurs.
    """
    print("Fetching CISA Known Exploited Vulnerabilities (KEV) catalog...")

    try:
        response = requests.get(CISA_KEV_URL, timeout=30)
        response.raise_for_status()
        data = response.json()
        vulns = data.get("vulnerabilities", [])
        print(f"CISA KEV download successful! Total known exploited CVEs: {len(vulns)}")
        return data

    except requests.exceptions.Timeout:
        print("ERROR (CISA): Request timed out. Try again shortly.")
    except requests.exceptions.ConnectionError:
        print("ERROR (CISA): Connection failed. Check your internet connection.")
    except requests.exceptions.HTTPError as err:
        print(f"ERROR (CISA HTTP): {err}")
    except ValueError:
        print("ERROR (CISA): Returned invalid JSON data.")

    return None


if __name__ == "__main__":
    result = fetch_cisa_kev()
    if result:
        sample = result.get("vulnerabilities", [])[:3]
        for item in sample:
            print(
                f"- {item.get('cveID')} | {item.get('vendorProject')} "
                f"| Added: {item.get('dateAdded')}"
            )
