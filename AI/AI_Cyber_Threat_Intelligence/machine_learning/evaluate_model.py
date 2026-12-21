"""
Phase 4: Model Evaluation & EPSS Baseline Comparison

Computes:
- Accuracy
- Weighted Precision, Recall, and F1-score
- Classification Report & Confusion Matrix
- Interactive Plotly Confusion Matrix saved to data/ml_reports/
- Side-by-side comparison against a simple EPSS-only baseline
"""

import pandas as pd
import plotly.express as px
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

from preprocessing.feature_engineering import epss_to_priority_baseline
from utils.config import DATA_DIR

ML_REPORTS_DIR = DATA_DIR / "ml_reports"


def evaluate_model(y_true, y_pred, model_name):
    """Calculate core classification metrics and print a readable report."""
    acc = accuracy_score(y_true, y_pred)
    prec = precision_score(y_true, y_pred, average="weighted", zero_division=0)
    rec = recall_score(y_true, y_pred, average="weighted", zero_division=0)
    f1 = f1_score(y_true, y_pred, average="weighted", zero_division=0)

    print(f"\n--- {model_name} ---")
    print(f"  Accuracy          : {acc:.4f}")
    print(f"  Weighted Precision: {prec:.4f}")
    print(f"  Weighted Recall   : {rec:.4f}")
    print(f"  Weighted F1-score : {f1:.4f}")
    print("\nPer-class report:")
    print(classification_report(y_true, y_pred, zero_division=0))

    labels = sorted(set(y_true) | set(y_pred))
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    print(f"Confusion Matrix (rows=Actual, cols=Predicted) | Labels: {labels}")
    print(cm)

    return {
        "model_name": model_name,
        "accuracy": round(float(acc), 4),
        "precision": round(float(prec), 4),
        "recall": round(float(rec), 4),
        "f1_score": round(float(f1), 4),
        "labels": labels,
        "confusion_matrix": cm.tolist(),
    }


def compare_with_epss_baseline(test_df, y_true, ml_pred, best_model_name):
    """
    Compare our ML model against a simple EPSS-only heuristic baseline.
    Reminder: EPSS predicts 30-day exploitation probability, whereas our ML target
    here is official CVSS severity — so they measure related but different risk aspects!
    """
    epss_pred = [epss_to_priority_baseline(val) for val in test_df["epss_score_num"]]
    epss_f1 = f1_score(y_true, epss_pred, average="weighted", zero_division=0)
    epss_acc = accuracy_score(y_true, epss_pred)

    ml_f1 = f1_score(y_true, ml_pred, average="weighted", zero_division=0)
    ml_acc = accuracy_score(y_true, ml_pred)

    print("\n" + "=" * 70)
    print("COMPARISON: ML PREDICTIONS VS. OFFICIAL EPSS BASELINE")
    print("=" * 70)
    print(f"  EPSS-only heuristic : Accuracy={epss_acc:.4f} | Weighted F1={epss_f1:.4f}")
    print(f"  {best_model_name:<19}: Accuracy={ml_acc:.4f} | Weighted F1={ml_f1:.4f}")

    comp_df = pd.DataFrame({
        "ml_predicted": ml_pred,
        "actual_cvss_severity": y_true,
        "official_epss": test_df["epss_score_num"].values,
    })
    print("\nAverage Official EPSS Score by ML Predicted Priority:")
    print(comp_df.groupby("ml_predicted")["official_epss"].agg(["count", "mean"]).to_string())


def save_confusion_matrix_html(cm_list, labels, model_name):
    """Save an interactive Plotly confusion matrix heatmap."""
    ML_REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    fig = px.imshow(
        cm_list,
        x=labels,
        y=labels,
        text_auto=True,
        color_continuous_scale="Blues",
        labels={"x": "Predicted Priority", "y": "Actual CVSS Severity", "color": "Count"},
        title=f"Confusion Matrix — {model_name} (Chronological Test Set)",
        template="plotly_dark",
    )
    out_path = ML_REPORTS_DIR / "confusion_matrix.html"
    fig.write_html(out_path)
    return out_path
