"""
Phase 4: Feature Engineering for Machine Learning Risk Prioritisation

Target Design (Defensible & Leak-Free):
- Target (`risk_label`): Official NVD `cvss_severity` mapped to
  Critical / High / Medium / Low.
- Why? Brand-new CVEs often arrive from NVD as UNSCORED. Predicting priority
  from text + EPSS + KEV + weakness + age lets us triage UNSCORED CVEs.
- NO LEAKAGE RULE: We strictly EXCLUDE `cvss_score`, `cvss_severity`,
  `cvss_version`, and `attack_vector` (derived from CVSS) from input features!
"""

import re
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from database.db import get_connection
from utils.config import DB_PATH

VALID_SEVERITIES = {
    "CRITICAL": "Critical",
    "HIGH": "High",
    "MEDIUM": "Medium",
    "LOW": "Low",
}

NUMERIC_FEATURES = ["epss_score_num", "epss_percentile_num", "is_known_exploited", "has_epss", "vuln_age_days", "desc_length"]
CATEGORICAL_FEATURES = ["cwe_group"]
TEXT_FEATURE = "clean_description"


def clean_text(text):
    """Simple text cleanup for TF-IDF: lowercase and collapse extra spaces."""
    if not text or not isinstance(text, str):
        return ""
    text = text.lower()
    text = re.sub(r"[^a-z0-9\s\-]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def load_vulnerabilities_df():
    """Read all collected vulnerability rows from SQLite into a DataFrame."""
    if not DB_PATH.exists():
        print(f"Database not found at: {DB_PATH}")
        print("Run `python main.py` first to collect real vulnerability data.")
        return pd.DataFrame()

    conn = get_connection()
    df = pd.read_sql_query("SELECT * FROM vulnerabilities", conn)
    conn.close()
    return df


def add_engineered_features(df, top_cwes=None):
    """
    Create safe, non-leaking ML input features from collected vulnerability rows.
    Notice: `cvss_score`, `cvss_severity`, and `attack_vector` are NOT used here.
    """
    data = df.copy()

    # 1. Text feature from vulnerability description
    data["clean_description"] = data["description"].apply(clean_text)
    data["desc_length"] = data["clean_description"].str.len().fillna(0).astype(float)

    # 2. EPSS numeric signals + missing indicator
    data["epss_score_num"] = pd.to_numeric(data["epss_score"], errors="coerce")
    data["epss_percentile_num"] = pd.to_numeric(data["epss_percentile"], errors="coerce")
    data["has_epss"] = data["epss_score_num"].notna().astype(float)

    # 3. Known exploited flag (CISA KEV)
    data["is_known_exploited"] = pd.to_numeric(data["is_known_exploited"], errors="coerce").fillna(0).astype(float)

    # 4. Vulnerability age in days (using collected_at vs published date)
    pub_dates = pd.to_datetime(data["published"], errors="coerce", utc=True)
    col_dates = pd.to_datetime(data["collected_at"], errors="coerce", utc=True)
    age_days = (col_dates - pub_dates).dt.total_seconds() / 86400.0
    data["vuln_age_days"] = age_days.clip(lower=0)

    # 5. Group rare CWE IDs into "OTHER" to keep encoding simple and clean
    cwe_series = data["cwe_id"].fillna("UNKNOWN").astype(str)
    if top_cwes is None:
        top_cwes = set(cwe_series.value_counts().head(15).index)
    data["cwe_group"] = cwe_series.where(cwe_series.isin(top_cwes), "OTHER")

    return data, top_cwes


def prepare_training_dataframe(raw_df):
    """
    Filter to rows that have an official NVD CVSS severity target
    and a valid publication date for chronological splitting.
    """
    df = raw_df.copy()
    df["risk_label"] = df["cvss_severity"].fillna("").str.upper().map(VALID_SEVERITIES)
    df = df[df["risk_label"].notna()].copy()

    df["published_dt"] = pd.to_datetime(df["published"], errors="coerce", utc=True)
    df = df[df["published_dt"].notna()].copy()

    # Sort strictly oldest -> newest for chronological train/test split
    df = df.sort_values("published_dt", ascending=True).reset_index(drop=True)
    return df


def chronological_split(df, test_ratio=0.25):
    """
    Split data by time (oldest records for training, newest for testing).
    Prevents future-data leakage — much more realistic than random splitting!
    """
    split_idx = int(len(df) * (1 - test_ratio))
    split_idx = max(1, min(split_idx, len(df) - 1))
    train_df = df.iloc[:split_idx].copy()
    test_df = df.iloc[split_idx:].copy()
    return train_df, test_df


def build_preprocessor(max_tfidf_features=500):
    """
    Build a Scikit-learn ColumnTransformer that converts numeric, categorical,
    and text columns into a single ML-ready feature matrix.
    """
    numeric_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])

    categorical_pipeline = Pipeline([
        ("onehot", OneHotEncoder(handle_unknown="ignore")),
    ])

    text_pipeline = TfidfVectorizer(
        max_features=max_tfidf_features,
        stop_words="english",
        ngram_range=(1, 2),
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_pipeline, NUMERIC_FEATURES),
            ("cat", categorical_pipeline, CATEGORICAL_FEATURES),
            ("txt", text_pipeline, TEXT_FEATURE),
        ]
    )
    return preprocessor


def epss_to_priority_baseline(epss_score):
    """
    Simple reference heuristic using ONLY official EPSS score (for comparison).
    Clearly NOT an official severity label — just a baseline to compare our ML model.
    """
    if epss_score is None or (isinstance(epss_score, float) and np.isnan(epss_score)):
        return "Low"
    if epss_score >= 0.70:
        return "Critical"
    if epss_score >= 0.30:
        return "High"
    if epss_score >= 0.10:
        return "Medium"
    return "Low"
