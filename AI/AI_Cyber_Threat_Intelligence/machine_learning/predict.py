"""
Phase 4: Generate & Store ML Risk Priority Predictions

Important:
- Stores ML predictions in a SEPARATE SQLite table (`ml_predictions`)
  so official NVD CVSS scores and FIRST EPSS scores are NEVER overwritten.
- Especially valuable for UNSCORED brand-new CVEs waiting for analyst review!

Run from the project root folder with:
    python -m machine_learning.predict
"""

from datetime import datetime, timezone

import joblib
import pandas as pd

from database.db import get_connection
from machine_learning.train_model import MODEL_PATH
from preprocessing.feature_engineering import (
    add_engineered_features,
    load_vulnerabilities_df,
)


def init_predictions_table():
    """Create the `ml_predictions` table if it does not already exist."""
    conn = get_connection()
    cursor = conn.cursor()
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS ml_predictions (
            cve_id TEXT PRIMARY KEY,
            predicted_priority TEXT,
            confidence REAL,
            model_name TEXT,
            predicted_at TEXT
        )
    """)
    conn.commit()
    conn.close()


def load_model_bundle():
    """Load the saved ML pipeline, label encoder, and feature metadata."""
    if not MODEL_PATH.exists():
        print(f"Model file not found at: {MODEL_PATH}")
        print("Run `python -m machine_learning.train_model` first.")
        return None
    return joblib.load(MODEL_PATH)


def predict_dataframe(df, bundle):
    """Run batch predictions on a DataFrame of vulnerability records."""
    top_cwes = set(bundle["top_cwes"])
    featured_df, _ = add_engineered_features(df, top_cwes=top_cwes)
    X = featured_df[bundle["feature_cols"]]

    pipeline = bundle["pipeline"]
    label_encoder = bundle["label_encoder"]

    pred_enc = pipeline.predict(X).astype(int)
    pred_labels = label_encoder.inverse_transform(pred_enc)

    if hasattr(pipeline, "predict_proba"):
        probs = pipeline.predict_proba(X)
        confidences = probs.max(axis=1)
    else:
        confidences = [None] * len(pred_labels)

    return pred_labels, confidences


def predict_single_cve(cve_dict):
    """
    Reusable helper for FastAPI (Phase 9) and Streamlit (Phase 10).
    Returns a dictionary with predicted priority and confidence.
    """
    bundle = load_model_bundle()
    if bundle is None:
        return None

    single_df = pd.DataFrame([cve_dict])
    labels, confs = predict_dataframe(single_df, bundle)
    return {
        "cve_id": cve_dict.get("cve_id", "UNKNOWN"),
        "ml_predicted_priority": str(labels[0]),
        "ml_confidence": round(float(confs[0]), 4) if confs[0] is not None else None,
        "model_name": bundle["model_name"],
    }


def save_predictions_to_db(cve_ids, pred_labels, confidences, model_name):
    """Upsert ML predictions into SQLite without touching official scores."""
    init_predictions_table()
    now = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.000Z")

    rows = [
        (
            cve_id,
            str(label),
            round(float(conf), 4) if conf is not None else None,
            model_name,
            now,
        )
        for cve_id, label, conf in zip(cve_ids, pred_labels, confidences)
    ]

    conn = get_connection()
    cursor = conn.cursor()
    cursor.executemany(
        """
        INSERT INTO ml_predictions (cve_id, predicted_priority, confidence, model_name, predicted_at)
        VALUES (?, ?, ?, ?, ?)
        ON CONFLICT(cve_id) DO UPDATE SET
            predicted_priority = excluded.predicted_priority,
            confidence = excluded.confidence,
            model_name = excluded.model_name,
            predicted_at = excluded.predicted_at
        """,
        rows,
    )
    conn.commit()
    conn.close()
    return len(rows)


def run_batch_predictions():
    """Score every CVE in SQLite and print sample predictions (highlighting UNSCORED CVEs)."""
    bundle = load_model_bundle()
    if bundle is None:
        return

    df = load_vulnerabilities_df()
    if df.empty:
        return

    pred_labels, confidences = predict_dataframe(df, bundle)
    saved = save_predictions_to_db(
        df["cve_id"].tolist(),
        pred_labels,
        confidences,
        bundle["model_name"],
    )

    print(f"Saved {saved} ML prediction(s) to table `ml_predictions` using {bundle['model_name']}.")

    # Show sample predictions for UNSCORED CVEs first (where ML adds immediate value!)
    preview = df[["cve_id", "cvss_severity", "epss_score"]].copy()
    preview["ml_predicted"] = pred_labels
    preview["confidence"] = [round(float(c), 3) if c is not None else None for c in confidences]

    unscored = preview[preview["cvss_severity"].fillna("UNSCORED") == "UNSCORED"]
    if not unscored.empty:
        print("\nSample ML Predictions for UNSCORED CVEs:")
        print(unscored.head(10).to_string(index=False))
    else:
        print("\nSample ML Predictions (official CVSS shown beside ML prediction):")
        print(preview.head(10).to_string(index=False))


if __name__ == "__main__":
    run_batch_predictions()
