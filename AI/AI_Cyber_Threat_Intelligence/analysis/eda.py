"""
Phase 3: Exploratory Data Analysis (EDA)

This script reads ONLY real collected data from your local SQLite database
(data/threat_intel.db), prints a clear beginner-friendly report, and saves
interactive Plotly HTML charts inside data/eda_reports/.

Run from the project root folder with:
    python -m analysis.eda
"""

import pandas as pd
import plotly.express as px

from database.db import get_connection
from utils.config import DATA_DIR, DB_PATH

REPORTS_DIR = DATA_DIR / "eda_reports"


def load_tables():
    """Load collected tables from SQLite into Pandas DataFrames."""
    if not DB_PATH.exists():
        print(f"Database not found at: {DB_PATH}")
        print("Please run `python main.py` first to collect real vulnerability data.")
        return None, None, None

    conn = get_connection()
    vuln_df = pd.read_sql_query("SELECT * FROM vulnerabilities", conn)
    url_df = pd.read_sql_query("SELECT * FROM malicious_urls", conn)
    log_df = pd.read_sql_query("SELECT * FROM collection_logs", conn)
    conn.close()

    if vuln_df.empty:
        print("The vulnerabilities table is currently empty.")
        print("Please run `python main.py` first to collect real vulnerability data.")
        return None, None, None

    return vuln_df, url_df, log_df


def print_overview(vuln_df, url_df):
    """Print dataset size, source breakdown, and KEV counts."""
    print("=" * 70)
    print("PHASE 3: EXPLORATORY DATA ANALYSIS (EDA)")
    print("=" * 70)
    print(f"Total unique vulnerabilities : {len(vuln_df)}")
    print(f"Total malicious URLs         : {len(url_df)}")

    exploited_count = int(vuln_df["is_known_exploited"].fillna(0).sum())
    print(f"Known exploited (CISA KEV)   : {exploited_count} ({exploited_count / len(vuln_df) * 100:.1f}%)")

    print("\n--- Records by Data Source ---")
    print(vuln_df["source"].fillna("UNKNOWN").value_counts().to_string())


def print_missing_values(vuln_df):
    """Show missing values per column (important before Machine Learning!)."""
    print("\n--- Missing Values Summary (Key Columns) ---")
    key_cols = [
        "description",
        "cvss_score",
        "attack_vector",
        "cwe_id",
        "vendor",
        "product",
        "epss_score",
        "epss_percentile",
    ]
    total_rows = len(vuln_df)
    for col in key_cols:
        if col in vuln_df.columns:
            missing = int(vuln_df[col].isna().sum())
            pct = (missing / total_rows) * 100
            print(f"  {col:<18}: {missing:>4} missing ({pct:>5.1f}%)")


def print_severity_and_epss(vuln_df):
    """Summarize CVSS severity levels and compare EPSS scores."""
    print("\n--- CVSS Severity Distribution ---")
    sev_counts = vuln_df["cvss_severity"].fillna("UNSCORED").value_counts()
    print(sev_counts.to_string())

    epss_valid = vuln_df.dropna(subset=["epss_score"])
    print("\n--- EPSS Score Summary (0.0 to 1.0) ---")
    if epss_valid.empty:
        print("  No EPSS scores available yet.")
        return

    print(
        f"  Scored CVEs : {len(epss_valid)} | "
        f"Min: {epss_valid['epss_score'].min():.4f} | "
        f"Median: {epss_valid['epss_score'].median():.4f} | "
        f"Mean: {epss_valid['epss_score'].mean():.4f} | "
        f"Max: {epss_valid['epss_score'].max():.4f}"
    )

    print("\n--- Average EPSS: Known Exploited (KEV) vs. Others ---")
    grouped = epss_valid.groupby("is_known_exploited")["epss_score"].agg(["count", "mean", "median"])
    for flag, row in grouped.iterrows():
        label = "CISA KEV (Exploited)" if flag == 1 else "Not in CISA KEV"
        print(f"  {label:<22}: count={int(row['count']):>3}, mean={row['mean']:.4f}, median={row['median']:.4f}")


def print_top_categories(vuln_df):
    """Print top vendors, weaknesses (CWE), and attack vectors."""
    print("\n--- Top 10 Affected Vendors ---")
    vendors = vuln_df["vendor"].dropna()
    if vendors.empty:
        print("  No vendor data available yet.")
    else:
        print(vendors.value_counts().head(10).to_string())

    print("\n--- Top 10 Weaknesses (CWE IDs) ---")
    cwes = vuln_df["cwe_id"].dropna()
    if cwes.empty:
        print("  No CWE data available yet.")
    else:
        print(cwes.value_counts().head(10).to_string())

    print("\n--- Attack Vector Distribution ---")
    vectors = vuln_df["attack_vector"].dropna()
    if vectors.empty:
        print("  No attack vector data available yet.")
    else:
        print(vectors.value_counts().to_string())


def print_urlhaus_and_logs(url_df, log_df):
    """Summarize URLhaus records (if present) and recent collection runs."""
    print("\n--- URLhaus Malicious URL Summary ---")
    if url_df.empty:
        print("  No URLhaus records yet (add URLHAUS_AUTH_KEY in .env to enable).")
    else:
        print("By status:")
        print(url_df["url_status"].fillna("unknown").value_counts().to_string())
        print("\nBy threat type:")
        print(url_df["threat"].fillna("unknown").value_counts().head(10).to_string())

    print("\n--- Recent Collection Log Entries ---")
    if log_df.empty:
        print("  No logs found.")
    else:
        print(log_df.tail(8)[["run_at", "source", "records_fetched", "records_saved", "status"]].to_string(index=False))


def save_severity_chart(vuln_df):
    """Save an interactive bar chart of CVSS severity distribution."""
    sev_df = (
        vuln_df["cvss_severity"]
        .fillna("UNSCORED")
        .value_counts()
        .reset_index()
    )
    sev_df.columns = ["severity", "count"]

    color_map = {
        "CRITICAL": "#ef4444",
        "HIGH": "#f97316",
        "MEDIUM": "#eab308",
        "LOW": "#22c55e",
        "UNSCORED": "#64748b",
    }

    fig = px.bar(
        sev_df,
        x="severity",
        y="count",
        color="severity",
        color_discrete_map=color_map,
        title="Vulnerability Severity Distribution (CVSS)",
        template="plotly_dark",
    )
    out_path = REPORTS_DIR / "severity_distribution.html"
    fig.write_html(out_path)
    return out_path


def save_cvss_vs_epss_chart(vuln_df):
    """Save a scatter plot comparing CVSS score vs. EPSS probability."""
    plot_df = vuln_df.dropna(subset=["cvss_score", "epss_score"]).copy()
    if plot_df.empty:
        return None

    plot_df["exploited_label"] = plot_df["is_known_exploited"].map(
        {1: "CISA KEV (Exploited)", 0: "Not in CISA KEV"}
    )

    fig = px.scatter(
        plot_df,
        x="cvss_score",
        y="epss_score",
        color="exploited_label",
        hover_data=["cve_id", "vendor", "product", "cwe_id"],
        title="CVSS Score vs. EPSS Exploitation Probability",
        labels={
            "cvss_score": "CVSS Base Score (Severity)",
            "epss_score": "EPSS Score (30-Day Exploit Probability)",
            "exploited_label": "Exploit Status",
        },
        template="plotly_dark",
    )
    out_path = REPORTS_DIR / "epss_vs_cvss.html"
    fig.write_html(out_path)
    return out_path


def save_top_vendors_chart(vuln_df):
    """Save a horizontal bar chart of the top 10 affected vendors."""
    vendors = vuln_df["vendor"].dropna()
    if vendors.empty:
        return None

    top_df = vendors.value_counts().head(10).reset_index()
    top_df.columns = ["vendor", "count"]
    top_df = top_df.sort_values("count", ascending=True)

    fig = px.bar(
        top_df,
        x="count",
        y="vendor",
        orientation="h",
        title="Top 10 Affected Vendors",
        template="plotly_dark",
    )
    out_path = REPORTS_DIR / "top_vendors.html"
    fig.write_html(out_path)
    return out_path


def save_top_cwes_chart(vuln_df):
    """Save a horizontal bar chart of the top 10 CWE weaknesses."""
    cwes = vuln_df["cwe_id"].dropna()
    if cwes.empty:
        return None

    top_df = cwes.value_counts().head(10).reset_index()
    top_df.columns = ["cwe_id", "count"]
    top_df = top_df.sort_values("count", ascending=True)

    fig = px.bar(
        top_df,
        x="count",
        y="cwe_id",
        orientation="h",
        title="Top 10 Weakness Types (CWE)",
        template="plotly_dark",
    )
    out_path = REPORTS_DIR / "top_cwes.html"
    fig.write_html(out_path)
    return out_path


def run_eda():
    """Run the full Phase 3 Exploratory Data Analysis."""
    vuln_df, url_df, log_df = load_tables()
    if vuln_df is None:
        return

    print_overview(vuln_df, url_df)
    print_missing_values(vuln_df)
    print_severity_and_epss(vuln_df)
    print_top_categories(vuln_df)
    print_urlhaus_and_logs(url_df, log_df)

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    saved_charts = [
        save_severity_chart(vuln_df),
        save_cvss_vs_epss_chart(vuln_df),
        save_top_vendors_chart(vuln_df),
        save_top_cwes_chart(vuln_df),
    ]

    print("\n--- Saved Interactive Plotly Charts ---")
    for chart_path in saved_charts:
        if chart_path:
            print(f"  {chart_path}")

    print("\nPhase 3 EDA complete!")


if __name__ == "__main__":
    run_eda()
