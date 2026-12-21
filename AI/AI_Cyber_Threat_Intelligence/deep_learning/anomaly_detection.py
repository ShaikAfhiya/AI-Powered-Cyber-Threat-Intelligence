"""
Phase 6: Anomaly Detection with Isolation Forest

Detects unusual patterns in collected vulnerability data:
1. Daily activity anomalies (sudden spikes in CVE count, average CVSS,
   high/critical share, or known exploited count).
2. Vendor activity anomalies (vendors with unusually high CVE volume,
   average severity, or exploitation count).

IMPORTANT DISCLAIMER:
An anomaly means a pattern looks statistically unusual compared to the rest
of the collected dataset. It does NOT automatically mean a cyberattack is
occurring (for example, a vendor may simply publish a scheduled Patch Tuesday batch).

No new packages needed — uses scikit-learn, pandas, and plotly (already installed).

Run from the project root folder:
    python -m deep_learning.anomaly_detection
"""

from datetime import datetime, timezone

import pandas as pd
import plotly.express as px
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler

from database.db import get_connection
from utils.config import DATA_DIR, DB_PATH

ANOMALY_REPORTS_DIR = DATA_DIR / "anomaly_reports"


def init_anomalies_table():
    """Create the `anomalies` table in SQLite if it does not already exist."""
    conn = get_connection()
    cursor = conn.cursor()
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS anomalies (
            anomaly_id TEXT PRIMARY KEY,
            anomaly_type TEXT,
            entity_key TEXT,
            anomaly_score REAL,
            is_anomaly INTEGER,
            reason TEXT,
            metrics_summary TEXT,
            detected_at TEXT
        )
    """)
    conn.commit()
    conn.close()


def load_data():
    """Load vulnerabilities from SQLite into a Pandas DataFrame."""
    if not DB_PATH.exists():
        print(f"Database not found at: {DB_PATH}. Run `python main.py` first.")
        return pd.DataFrame()

    conn = get_connection()
    df = pd.read_sql_query("SELECT * FROM vulnerabilities", conn)
    conn.close()
    return df


def build_daily_features(df):
    """Aggregate vulnerability records into one row per publication date."""
    work = df.copy()
    work["pub_dt"] = pd.to_datetime(work["published"], errors="coerce", utc=True)
    work = work[work["pub_dt"].notna()].copy()
    if work.empty:
        return pd.DataFrame()

    work["pub_date"] = work["pub_dt"].dt.strftime("%Y-%m-%d")
    work["cvss_num"] = pd.to_numeric(work["cvss_score"], errors="coerce")
    work["is_high_crit"] = work["cvss_severity"].fillna("").str.upper().isin(["CRITICAL", "HIGH"]).astype(int)
    work["is_kev"] = pd.to_numeric(work["is_known_exploited"], errors="coerce").fillna(0).astype(int)

    daily = work.groupby("pub_date").agg(
        vuln_count=("cve_id", "count"),
        avg_cvss=("cvss_num", "mean"),
        high_crit_ratio=("is_high_crit", "mean"),
        kev_count=("is_kev", "sum"),
    ).reset_index()

    daily["avg_cvss"] = daily["avg_cvss"].fillna(daily["avg_cvss"].median() if daily["avg_cvss"].notna().any() else 0.0)
    return daily.sort_values("pub_date").reset_index(drop=True)


def build_vendor_features(df):
    """Aggregate vulnerability records into one row per vendor."""
    work = df.copy()
    work["vendor_clean"] = work["vendor"].fillna("").astype(str).str.strip().str.lower()
    work = work[work["vendor_clean"] != ""].copy()
    if work.empty:
        return pd.DataFrame()

    work["cvss_num"] = pd.to_numeric(work["cvss_score"], errors="coerce")
    work["is_kev"] = pd.to_numeric(work["is_known_exploited"], errors="coerce").fillna(0).astype(int)

    vendors = work.groupby("vendor_clean").agg(
        vuln_count=("cve_id", "count"),
        avg_cvss=("cvss_num", "mean"),
        kev_count=("is_kev", "sum"),
    ).reset_index()

    vendors["avg_cvss"] = vendors["avg_cvss"].fillna(vendors["avg_cvss"].median() if vendors["avg_cvss"].notna().any() else 0.0)
    return vendors


def explain_deviation(row, df_stats, feature_cols, labels_map):
    """
    Create a plain-English explanation of WHY a day or vendor was flagged.
    Compares each feature to the dataset mean and standard deviation (z-score).
    """
    reasons = []
    for col in feature_cols:
        mean_val = df_stats[col].mean()
        std_val = df_stats[col].std()
        val = row[col]
        if std_val and std_val > 0:
            z = (val - mean_val) / std_val
            if z >= 1.5:
                reasons.append(f"unusually high {labels_map[col]} ({val:.2f} vs avg {mean_val:.2f})")
            elif z <= -1.5:
                reasons.append(f"unusually low {labels_map[col]} ({val:.2f} vs avg {mean_val:.2f})")

    if not reasons:
        return "Unusual combination of metrics relative to baseline (not necessarily a cyberattack)."
    return "; ".join(reasons) + " (statistical anomaly, not necessarily a cyberattack)."


def run_isolation_forest(df, feature_cols, contamination=0.15):
    """
    Fit Isolation Forest on standardized numeric features.
    Returns DataFrame with `anomaly_score` (higher = more unusual) and `is_anomaly` (1/0).
    """
    if len(df) < 5:
        print("  Not enough groups (<5) for Isolation Forest. Collect more data first.")
        return pd.DataFrame()

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(df[feature_cols])

    model = IsolationForest(
        n_estimators=150,
        contamination=contamination,
        random_state=42,
    )
    preds = model.fit_predict(X_scaled)
    # decision_function returns negative values for outliers -> negate so higher = more unusual
    raw_scores = -model.decision_function(X_scaled)

    result = df.copy()
    result["anomaly_score"] = raw_scores.round(4)
    result["is_anomaly"] = (preds == -1).astype(int)
    return result


def save_anomalies_to_db(records):
    """Upsert anomaly detection results into SQLite."""
    if not records:
        return 0

    conn = get_connection()
    cursor = conn.cursor()
    cursor.executemany(
        """
        INSERT INTO anomalies (
            anomaly_id, anomaly_type, entity_key, anomaly_score,
            is_anomaly, reason, metrics_summary, detected_at
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
        ON CONFLICT(anomaly_id) DO UPDATE SET
            anomaly_score = excluded.anomaly_score,
            is_anomaly = excluded.is_anomaly,
            reason = excluded.reason,
            metrics_summary = excluded.metrics_summary,
            detected_at = excluded.detected_at
        """,
        records,
    )
    conn.commit()
    conn.close()
    return len(records)


def save_daily_anomaly_chart(daily_res):
    """Save an interactive Plotly chart highlighting unusual daily vulnerability activity."""
    if daily_res.empty:
        return None

    ANOMALY_REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    plot_df = daily_res.copy()
    plot_df["status"] = plot_df["is_anomaly"].map({1: "Anomaly (Unusual)", 0: "Normal"})

    fig = px.scatter(
        plot_df,
        x="pub_date",
        y="vuln_count",
        color="status",
        size="vuln_count",
        color_discrete_map={"Anomaly (Unusual)": "#ef4444", "Normal": "#38bdf8"},
        hover_data=["avg_cvss", "high_crit_ratio", "kev_count", "anomaly_score"],
        title="Daily Vulnerability Activity & Isolation Forest Anomalies",
        labels={"pub_date": "Publication Date", "vuln_count": "CVEs Published"},
        template="plotly_dark",
    )
    out_path = ANOMALY_REPORTS_DIR / "daily_anomalies.html"
    fig.write_html(out_path)
    return out_path


def run_anomaly_detection():
    """Run Phase 6 daily and vendor anomaly detection."""
    print("=" * 70)
    print("PHASE 6: ANOMALY DETECTION (ISOLATION FOREST)")
    print("=" * 70)
    print("Note: Flagged anomalies are statistically unusual patterns, NOT confirmed cyberattacks.\n")

    df = load_data()
    if df.empty:
        return

    init_anomalies_table()
    now = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.000Z")
    all_db_rows = []

    # 1. Daily vulnerability activity anomalies
    daily_df = build_daily_features(df)
    daily_cols = ["vuln_count", "avg_cvss", "high_crit_ratio", "kev_count"]
    daily_labels = {
        "vuln_count": "daily CVE count",
        "avg_cvss": "average CVSS score",
        "high_crit_ratio": "high/critical ratio",
        "kev_count": "known exploited count",
    }

    print(f"[1/2] Checking {len(daily_df)} day(s) for unusual vulnerability spikes/shifts...")
    daily_res = run_isolation_forest(daily_df, daily_cols, contamination=0.15)
    if not daily_res.empty:
        flagged_days = daily_res[daily_res["is_anomaly"] == 1]
        print(f"  Flagged {len(flagged_days)} unusual day(s):")
        for _, row in daily_res.iterrows():
            reason = (
                explain_deviation(row, daily_res, daily_cols, daily_labels)
                if row["is_anomaly"] == 1
                else "Within normal daily range."
            )
            summary = f"count={int(row['vuln_count'])}, avg_cvss={row['avg_cvss']:.2f}, high_crit={row['high_crit_ratio']:.2f}, kev={int(row['kev_count'])}"
            all_db_rows.append((
                f"daily::{row['pub_date']}",
                "daily_activity",
                row["pub_date"],
                float(row["anomaly_score"]),
                int(row["is_anomaly"]),
                reason,
                summary,
                now,
            ))
            if row["is_anomaly"] == 1:
                print(f"    - {row['pub_date']} (score={row['anomaly_score']:.3f}): {reason}")

        chart_path = save_daily_anomaly_chart(daily_res)
        if chart_path:
            print(f"  Saved chart: {chart_path}")

    # 2. Vendor-specific activity anomalies
    vendor_df = build_vendor_features(df)
    vendor_cols = ["vuln_count", "avg_cvss", "kev_count"]
    vendor_labels = {
        "vuln_count": "vendor CVE count",
        "avg_cvss": "average CVSS score",
        "kev_count": "known exploited count",
    }

    print(f"\n[2/2] Checking {len(vendor_df)} vendor(s) for unusual activity...")
    vendor_res = run_isolation_forest(vendor_df, vendor_cols, contamination=0.10)
    if not vendor_res.empty:
        flagged_vendors = vendor_res[vendor_res["is_anomaly"] == 1]
        print(f"  Flagged {len(flagged_vendors)} unusual vendor(s):")
        for _, row in vendor_res.iterrows():
            reason = (
                explain_deviation(row, vendor_res, vendor_cols, vendor_labels)
                if row["is_anomaly"] == 1
                else "Within normal vendor range."
            )
            summary = f"count={int(row['vuln_count'])}, avg_cvss={row['avg_cvss']:.2f}, kev={int(row['kev_count'])}"
            all_db_rows.append((
                f"vendor::{row['vendor_clean']}",
                "vendor_activity",
                row["vendor_clean"],
                float(row["anomaly_score"]),
                int(row["is_anomaly"]),
                reason,
                summary,
                now,
            ))
            if row["is_anomaly"] == 1:
                print(f"    - {row['vendor_clean']} (score={row['anomaly_score']:.3f}): {reason}")

    saved = save_anomalies_to_db(all_db_rows)
    print(f"\nSaved {saved} anomaly monitoring record(s) to SQLite table `anomalies`.")
    print("Phase 6 anomaly detection complete!")


if __name__ == "__main__":
    run_anomaly_detection()
