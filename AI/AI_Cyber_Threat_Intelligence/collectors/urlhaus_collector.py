"""
Phase 2: URLhaus (abuse.ch) Malicious URL Collector

Why URLhaus?
- Tracks active malicious URLs distributing malware.
- Adds real-world malware indicator context to our threat intelligence database.

Important:
- URLhaus requires a free Auth-Key from https://auth.abuse.ch/
- Add it to your .env file as: URLHAUS_AUTH_KEY=your_key_here
- If you have not added the key yet, this script skips cleanly instead of crashing.
"""

import requests

from utils.config import URLHAUS_RECENT_URL, get_env_key


def fetch_recent_malicious_urls(limit=50):
    """
    Fetch recent malicious URLs from the official URLhaus API.
    Returns a list of raw URL records, or an empty list if skipped or failed.
    """
    auth_key = get_env_key("URLHAUS_AUTH_KEY")
    if not auth_key:
        print(
            "SKIPPED (URLhaus): No URLHAUS_AUTH_KEY found in .env. "
            "Get a free key at https://auth.abuse.ch/ to enable this feed."
        )
        return []

    print(f"Fetching up to {limit} recent malicious URLs from URLhaus...")
    headers = {"Auth-Key": auth_key}
    url = f"{URLHAUS_RECENT_URL}limit/{int(limit)}/"

    try:
        response = requests.get(url, headers=headers, timeout=30)
        response.raise_for_status()
        data = response.json()

        if data.get("query_status") != "ok":
            print(f"URLhaus query status: {data.get('query_status')}")
            return []

        urls = data.get("urls", [])
        print(f"URLhaus fetch successful! Received {len(urls)} malicious URL record(s).")
        return urls

    except requests.exceptions.Timeout:
        print("ERROR (URLhaus): Request timed out.")
    except requests.exceptions.ConnectionError:
        print("ERROR (URLhaus): Connection failed. Check your internet connection.")
    except requests.exceptions.HTTPError as err:
        status_code = err.response.status_code if err.response is not None else "Unknown"
        if status_code in (401, 403):
            print("ERROR (URLhaus): Invalid or unauthorized Auth-Key. Check URLHAUS_AUTH_KEY in .env.")
        else:
            print(f"ERROR (URLhaus HTTP {status_code}): {err}")
    except ValueError:
        print("ERROR (URLhaus): Invalid JSON data returned.")

    return []


if __name__ == "__main__":
    results = fetch_recent_malicious_urls(limit=5)
    for item in results:
        print(f"- [{item.get('url_status')}] {item.get('threat')} | {item.get('host')}")
