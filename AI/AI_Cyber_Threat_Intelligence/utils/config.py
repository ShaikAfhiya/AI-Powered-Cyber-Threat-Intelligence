"""
Simple configuration file shared across the project.
Keeps URLs, file paths, and environment variable loading in one place.
"""

import os
from pathlib import Path
from dotenv import load_dotenv

# Base project folder: AI_Cyber_Threat_Intelligence/
BASE_DIR = Path(__file__).resolve().parent.parent

# Load variables from .env in the project root
load_dotenv(BASE_DIR / ".env")

# Local SQLite database path (folder is created automatically)
DATA_DIR = BASE_DIR / "data"
DB_PATH = DATA_DIR / "threat_intel.db"

# Official public API endpoints
NVD_API_URL = "https://services.nvd.nist.gov/rest/json/cves/2.0"
CISA_KEV_URL = "https://www.cisa.gov/sites/default/files/feeds/known_exploited_vulnerabilities.json"
EPSS_API_URL = "https://api.first.org/data/v1/epss"
URLHAUS_RECENT_URL = "https://urlhaus-api.abuse.ch/v1/urls/recent/"


def get_env_key(key_name):
    """Read an optional API key from .env and return None if empty."""
    value = os.getenv(key_name, "").strip()
    return value if value else None
