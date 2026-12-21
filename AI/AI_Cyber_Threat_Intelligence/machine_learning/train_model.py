"""
Phase 4: Train & Compare ML Risk Prioritisation Models

Models compared:
1. Logistic Regression (fast, interpretable baseline)
2. Random Forest (ensemble of decision trees)
3. XGBoost (gradient boosted decision trees)

Run from the project root folder with:
    python -m machine_learning.train_model
"""

import json
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import xgboost as xgb
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder
from xgboost import XGBClassifier

from machine_learning.evaluate_model import (
    compare_with_epss_baseline,
    evaluate_model,
    save_confusion_matrix_html,
)
from preprocessing.feature_engineering import (
    CATEGORICAL_FEATURES,
    NUMERIC_FEATURES,
    TEXT_FEATURE,
    add_engineered_features,
    build_preprocessor,
    chronological_split,
    load_vulnerabilities_df,
    prepare_training_dataframe,
)
from utils.config import BASE_DIR

MODELS_DIR = BASE_DIR / "models"
MODEL_PATH = MODELS_DIR / "risk_model.joblib"
METADATA_PATH = MODELS_DIR / "model_metadata.json"


def build_models(num_classes):
    """Return a dictionary of beginner-friendly ML classifiers."""
    xgb_kwargs = {
        "n_estimators": 150,
        "max_depth": 4,
        "learning_rate": 0.1,
        "eval_metric": "mlogloss" if num_classes > 2 else "logloss",
        "random_state": 42,
    }
    # Compatibility helper for older XGBoost 1.x environments (like some Anaconda installs)
    if int(xgb.__version__.split(".")[0]) < 2:
        xgb_kwargs["use_label_encoder"] = False

    return {
        "Logistic Regression": LogisticRegression(
            max_iter=1000,
            class_weight="balanced",
            random_state=42,
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=200,
            class_weight="balanced",
            random_state=42,
        ),
        "XGBoost": XGBClassifier(**xgb_kwargs),
    }


def train_and_evaluate():
    """Run the full Phase 4 training, evaluation, and model saving workflow."""
    print("=" * 70)
    print("PHASE 4: MACHINE LEARNING RISK PRIORITISATION")
    print("=" * 70)

    raw_df = load_vulnerabilities_df()
    if raw_df.empty:
        return

    scored_df = prepare_training_dataframe(raw_df)
    print(f"Total rows in SQLite           : {len(raw_df)}")
    print(f"Rows with official CVSS label  : {len(scored_df)}")

    if len(scored_df) < 20:
        print("\nNOT ENOUGH LABELED DATA TO TRAIN A RELIABLE MODEL.")
        print("Collect more historical CVEs first (e.g. run main.py with nvd_days_back=30).")
        return

    if len(scored_df) < 200:
        print(
            "\nNOTE: Dataset is still small (<200 scored rows). Metrics will fluctuate.\n"
            "For stronger results, collect more days of real NVD history in Phase 2."
        )

    print("\nTarget class distribution (Official NVD CVSS Severity):")
    print(scored_df["risk_label"].value_counts().to_string())

    # Chronological split: oldest 75% -> train, newest 25% -> test (prevents future leakage)
    train_raw, test_raw = chronological_split(scored_df, test_ratio=0.25)
    print(f"\nChronological split:")
    print(f"  Train set: {len(train_raw)} rows ({train_raw['published_dt'].min().date()} to {train_raw['published_dt'].max().date()})")
    print(f"  Test set : {len(test_raw)} rows ({test_raw['published_dt'].min().date()} to {test_raw['published_dt'].max().date()})")

    # Fit CWE top categories ONLY on training data (prevents data leakage!)
    train_df, top_cwes = add_engineered_features(train_raw, top_cwes=None)
    test_df, _ = add_engineered_features(test_raw, top_cwes=top_cwes)

    feature_cols = NUMERIC_FEATURES + CATEGORICAL_FEATURES + [TEXT_FEATURE]
    X_train = train_df[feature_cols]
    X_test = test_df[feature_cols]
    y_train_str = train_df["risk_label"].tolist()
    y_test_str = test_df["risk_label"].tolist()

    # Encode labels to integers (required by XGBoost)
    label_encoder = LabelEncoder()
    y_train_enc = label_encoder.fit_transform(y_train_str)

    if len(label_encoder.classes_) < 2:
        print("\nTraining set only contains 1 severity class. Collect more diverse CVEs first.")
        return

    models = build_models(num_classes=len(label_encoder.classes_))
    all_metrics = []
    best_bundle = None

    for name, classifier in models.items():
        preprocessor = build_preprocessor(max_tfidf_features=500)
        pipeline = Pipeline([
            ("preprocessor", preprocessor),
            ("classifier", classifier),
        ])

        try:
            # XGBoost 1.x + NumPy 2.x expects float labels to avoid copy=False crash
            fit_target = (
                y_train_enc.astype(np.float32)
                if name == "XGBoost" and int(xgb.__version__.split(".")[0]) < 2
                else y_train_enc
            )
            pipeline.fit(X_train, fit_target)
            pred_enc = pipeline.predict(X_test).astype(int)
            pred_str = label_encoder.inverse_transform(pred_enc)
        except Exception as err:
            print(f"\nSKIPPED {name}: {err}")
            if name == "XGBoost":
                print("  Tip: Upgrade XGBoost for NumPy 2.x compatibility with: pip install --upgrade xgboost")
            continue

        metrics = evaluate_model(y_test_str, pred_str, name)
        all_metrics.append(metrics)

        if best_bundle is None or metrics["f1_score"] > best_bundle["metrics"]["f1_score"]:
            best_bundle = {
                "model_name": name,
                "pipeline": pipeline,
                "pred_str": pred_str,
                "metrics": metrics,
            }

    if best_bundle is None:
        print("\nERROR: No models succeeded in training.")
        return

    best_name = best_bundle["model_name"]
    print("\n" + "=" * 70)
    print("MODEL COMPARISON SUMMARY (Sorted by Weighted F1-score)")
    print("=" * 70)
    for m in sorted(all_metrics, key=lambda x: x["f1_score"], reverse=True):
        print(
            f"  {m['model_name']:<22} | Acc: {m['accuracy']:.4f} | "
            f"Prec: {m['precision']:.4f} | Rec: {m['recall']:.4f} | F1: {m['f1_score']:.4f}"
        )
    print(f"\nBest model selected: {best_name}")

    # Compare best ML model with official EPSS heuristic baseline
    compare_with_epss_baseline(test_df, y_test_str, best_bundle["pred_str"], best_name)

    # Save interactive confusion matrix HTML
    cm_path = save_confusion_matrix_html(
        best_bundle["metrics"]["confusion_matrix"],
        best_bundle["metrics"]["labels"],
        best_name,
    )
    print(f"\nSaved confusion matrix chart to: {cm_path}")

    # Save trained artifact bundle
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    artifact = {
        "model_name": best_name,
        "pipeline": best_bundle["pipeline"],
        "label_encoder": label_encoder,
        "top_cwes": sorted(top_cwes),
        "feature_cols": feature_cols,
    }
    joblib.dump(artifact, MODEL_PATH)

    metadata = {
        "model_name": best_name,
        "trained_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.000Z"),
        "target_definition": "Official NVD CVSS Severity (Critical/High/Medium/Low)",
        "note": "ML predictions are separate from official CVSS and EPSS scores.",
        "train_rows": len(train_df),
        "test_rows": len(test_df),
        "classes": label_encoder.classes_.tolist(),
        "best_metrics": best_bundle["metrics"],
        "all_models": all_metrics,
    }
    with open(METADATA_PATH, "w", encoding="utf-8") as file:
        json.dump(metadata, file, indent=2)

    print(f"Saved trained model to      : {MODEL_PATH}")
    print(f"Saved model metadata to     : {METADATA_PATH}")
    print("\nPhase 4 training complete!")


if __name__ == "__main__":
    train_and_evaluate()
