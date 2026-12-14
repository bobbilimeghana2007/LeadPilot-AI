"""Train and evaluate the Random Forest lead-scoring pipeline on UCI Bank Marketing data."""
from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score, precision_recall_curve, roc_auc_score, average_precision_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict, train_test_split
from sklearn.pipeline import Pipeline

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from config import Config
from ml.evaluate import (
    compute_classification_metrics,
    compute_permutation_feature_importance,
    generate_evaluation_plots,
)
from ml.preprocessing import (
    RAW_FEATURE_COLUMNS,
    BankFeatureEngineer,
    build_classification_preprocessor,
)


def inspect_dataset(df: pd.DataFrame) -> Dict[str, Any]:
    """Compute exact factual dataset diagnostics from bank-full.csv."""
    target_counts = df["y"].value_counts().to_dict()
    total = len(df)
    yes_count = int(target_counts.get("yes", 0))
    no_count = int(target_counts.get("no", 0))
    pdays_neg1 = int((df["pdays"] == -1).sum())
    pdays_999 = int((df["pdays"] == 999).sum())
    null_total = int(df.isna().sum().sum())
    duplicates = int(df.duplicated().sum())

    return {
        "rows": int(total),
        "columns": int(df.shape[1]),
        "column_names": list(df.columns),
        "missing_values_total": null_total,
        "duplicate_rows": duplicates,
        "target_counts": {"no": no_count, "yes": yes_count},
        "target_positive_rate_pct": round(100.0 * yes_count / total, 2),
        "pdays_minus_one_count": pdays_neg1,
        "pdays_999_count": pdays_999,
        "previously_contacted_count": int(total - pdays_neg1 - pdays_999),
        "numeric_summary": {
            col: {
                "min": float(df[col].min()),
                "median": float(df[col].median()),
                "mean": round(float(df[col].mean()), 2),
                "max": float(df[col].max()),
            }
            for col in ["age", "balance", "day", "campaign", "pdays", "previous"]
        },
    }


def write_dataset_report(dataset_stats: Dict[str, Any], out_path: Path) -> None:
    """Write factual dataset inspection report to docs/dataset_report.md."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tc = dataset_stats["target_counts"]
    lines = [
        "# UCI Bank Marketing Dataset Inspection Report",
        "",
        "## Source & Attribution",
        "- **Dataset**: Bank Marketing (`data/bank-full.csv`), UCI Machine Learning Repository (ID 222)",
        "- **URL**: https://archive.ics.uci.edu/dataset/222/bank+marketing",
        "- **Citation**: S. Moro, R. Laureano, and P. Cortez (2011), *Using Data Mining for Bank Direct Marketing: An Application of the CRISP-DM Methodology*, ESM'2011.",
        "- **License**: Creative Commons Attribution 4.0 International (CC BY 4.0).",
        "",
        "## Verified Dataset Statistics",
        f"- **Total Records**: {dataset_stats['rows']:,}",
        f"- **Total Original Columns**: {dataset_stats['columns']} (16 input attributes + target `y`)",
        f"- **Missing Values (`NaN`)**: {dataset_stats['missing_values_total']}",
        f"- **Exact Duplicate Rows**: {dataset_stats['duplicate_rows']}",
        f"- **Class Distribution**: `no` = {tc['no']:,} ({100 - dataset_stats['target_positive_rate_pct']:.2f}%), `yes` = {tc['yes']:,} ({dataset_stats['target_positive_rate_pct']:.2f}%)",
        "",
        "## Critical Data Leakage & Sentinel Handling Decisions",
        "1. **Exclusion of `duration`**: `duration` records call length in seconds *after* the call completes. Including it leaks target information and makes pre-call lead scoring unrealistic. It is dropped in `BankFeatureEngineer` and never collected in pre-call lead forms.",
        f"2. **`pdays` Sentinel Discovery**: Direct inspection of `bank-full.csv` confirmed **{dataset_stats['pdays_minus_one_count']:,}** records with `pdays = -1` (client not previously contacted) and **{dataset_stats['pdays_999_count']}** records with `pdays = 999`. `BankFeatureEngineer` handles both `-1` and `999` by creating a binary `previously_contacted` indicator and setting `pdays_clean = 0` for uncontacted leads.",
        "3. **Stratified Splitting & Pipeline Isolation**: A stratified 80/20 train/test split (`random_state=42`) is applied before any scaling or encoding. `StandardScaler` and `OneHotEncoder` are fitted solely inside the Scikit-learn `Pipeline` on training folds.",
        "4. **Class Imbalance**: Because positive subscriptions represent only "
        f"{dataset_stats['target_positive_rate_pct']:.2f}% of records, the Random Forest uses `class_weight='balanced_subsample'`.",
        "",
        "## Numeric Feature Ranges (Observed)",
        "| Feature | Min | Median | Mean | Max |",
        "|---|---:|---:|---:|---:|",
    ]
    for col, s in dataset_stats["numeric_summary"].items():
        lines.append(f"| `{col}` | {s['min']:.0f} | {s['median']:.1f} | {s['mean']:.2f} | {s['max']:.0f} |")

    out_path.write_text("\n".join(lines), encoding="utf-8")


def write_model_evaluation_report(metadata: Dict[str, Any], out_path: Path) -> None:
    """Write factual model evaluation report to docs/model_evaluation.md."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    m = metadata["test_metrics"]
    cv = metadata["cv_validation"]
    cm = m["confusion_matrix"]
    lines = [
        "# LeadPilot AI — Random Forest Model Evaluation Report",
        "",
        f"- **Model Version**: `{metadata['model_version']}`",
        f"- **Trained At (UTC)**: `{metadata['trained_at']}`",
        f"- **Training Samples**: {metadata['train_samples']:,} | **Held-Out Test Samples**: {metadata['test_samples']:,}",
        f"- **Input Features Used**: {len(metadata['raw_features'])} pre-call features (`duration` excluded)",
        "",
        "## Cross-Validation Threshold & Validation Analysis (Training Set Only)",
        "- Threshold calibration and out-of-fold validation were performed via **5-fold Stratified CV on the 80% training split** (the 20% test set remained untouched).",
        f"- **CV Out-of-Fold ROC-AUC**: `{cv['cv_roc_auc']}`",
        f"- **CV Out-of-Fold PR-AUC**: `{cv['cv_pr_auc']}`",
        f"- **CV Optimal F1 Threshold**: `{cv['cv_optimal_f1_threshold']}` (CV F1 = `{cv['cv_optimal_f1_score']}`)",
        f"- **Operational Priority Tiers**: `Low` (< {metadata['thresholds']['medium']}), `Medium` ({metadata['thresholds']['medium']} – {metadata['thresholds']['high']}), `High` (>= {metadata['thresholds']['high']})",
        "",
        "## Held-Out Test Set Performance (At Operational Decision Threshold = "
        f"{metadata['decision_threshold']})",
        f"- **Accuracy**: `{m['accuracy']}`",
        f"- **Precision (Positive Class `yes`)**: `{m['precision']}`",
        f"- **Recall (Positive Class `yes`)**: `{m['recall']}`",
        f"- **F1-Score (Positive Class `yes`)**: `{m['f1_score']}`",
        f"- **ROC-AUC**: `{m['roc_auc']}`",
        f"- **Precision-Recall AUC (Average Precision)**: `{m['pr_auc']}`",
        "",
        "### Confusion Matrix (Held-Out Test Set)",
        "| | Predicted No (0) | Predicted Yes (1) |",
        "|---|---:|---:|",
        f"| **Actual No (0)** | {cm['tn']:,} (TN) | {cm['fp']:,} (FP) |",
        f"| **Actual Yes (1)** | {cm['fn']:,} (FN) | {cm['tp']:,} (TP) |",
        "",
        "### Priority Tier Conversion Lift (Held-Out Test Set)",
        "| Priority Tier | Lead Count | Share (%) | Actual Positive Outcomes | Observed Conversion Rate (%) |",
        "|---|---:|---:|---:|---:|",
    ]
    for t in m["tier_calibration"]:
        lines.append(
            f"| **{t['tier']}** | {t['count']:,} | {t['share_pct']:.2f}% | {t['actual_positives']:,} | {t['actual_conversion_rate_pct']:.2f}% |"
        )

    lines.extend(
        [
            "",
            "## Top Pre-Call Drivers (Held-Out Permutation Importance, ROC-AUC)",
            "| Rank | Feature | Mean Importance | Std Dev |",
            "|---:|---|---:|---:|",
        ]
    )
    for idx, feat in enumerate(metadata["permutation_importance"][:10], start=1):
        lines.append(
            f"| {idx} | {feat['label']} (`{feat['feature']}`) | {feat['importance_mean']:.5f} | {feat['importance_std']:.5f} |"
        )

    lines.extend(
        [
            "",
            "## Scope & Limitations",
            "- The model predicts term-deposit subscription on the UCI Portuguese Bank Marketing dataset as a proxy for marketing campaign conversion.",
            "- Predictions represent statistical probabilities, not guaranteed conversions, and have not been validated across unrelated industries without domain retraining.",
        ]
    )

    out_path.write_text("\n".join(lines), encoding="utf-8")


def train_and_evaluate(
    data_path: Path | None = None,
    model_path: Path | None = None,
    metadata_path: Path | None = None,
    plots_dir: Path | None = None,
) -> Dict[str, Any]:
    """Run complete leakage-safe training, CV validation, held-out testing, and artifact saving."""
    data_path = Path(data_path or Config.DATA_PATH)
    model_path = Path(model_path or Config.PREDICTION_MODEL_PATH)
    metadata_path = Path(metadata_path or Config.MODEL_METADATA_PATH)
    plots_dir = Path(plots_dir or Config.ML_PLOTS_DIR)

    if not data_path.exists():
        raise FileNotFoundError(
            f"Dataset file not found at '{data_path}'. Please place UCI bank-full.csv at data/bank-full.csv."
        )

    print(f"[LeadPilot ML] Loading dataset from {data_path} ...")
    df = pd.read_csv(data_path, sep=";")
    dataset_stats = inspect_dataset(df)

    # Separate features & target; explicitly exclude 'duration' and 'y'
    X = df[RAW_FEATURE_COLUMNS].copy()
    y = (df["y"].astype(str).str.strip().str.lower() == "yes").astype(int).to_numpy()

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )

    def _build_pipeline() -> Pipeline:
        return Pipeline(
            steps=[
                ("engineer", BankFeatureEngineer()),
                ("preprocess", build_classification_preprocessor()),
                (
                    "classifier",
                    RandomForestClassifier(
                        n_estimators=250,
                        max_depth=18,
                        min_samples_leaf=4,
                        max_features="sqrt",
                        class_weight="balanced_subsample",
                        random_state=42,
                        n_jobs=-1,
                    ),
                ),
            ]
        )

    print("[LeadPilot ML] Running 5-fold Stratified CV on training split for threshold validation...")
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    cv_probs = cross_val_predict(
        _build_pipeline(), X_train, y_train, cv=cv, method="predict_proba", n_jobs=1
    )[:, 1]

    cv_prec, cv_rec, cv_thresh = precision_recall_curve(y_train, cv_probs)
    f1_vals = (2 * cv_prec[:-1] * cv_rec[:-1]) / np.clip(cv_prec[:-1] + cv_rec[:-1], 1e-9, None)
    best_idx = int(np.argmax(f1_vals))
    cv_optimal_thresh = round(float(cv_thresh[best_idx]), 3)
    cv_optimal_f1 = round(float(f1_vals[best_idx]), 4)

    cv_validation = {
        "cv_folds": 5,
        "cv_roc_auc": round(float(roc_auc_score(y_train, cv_probs)), 4),
        "cv_pr_auc": round(float(average_precision_score(y_train, cv_probs)), 4),
        "cv_optimal_f1_threshold": cv_optimal_thresh,
        "cv_optimal_f1_score": cv_optimal_f1,
    }
    print(
        f"[LeadPilot ML] CV ROC-AUC={cv_validation['cv_roc_auc']}, "
        f"CV PR-AUC={cv_validation['cv_pr_auc']}, "
        f"CV Best F1 Threshold={cv_optimal_thresh}"
    )

    print("[LeadPilot ML] Fitting final Random Forest pipeline on 80% training split...")
    pipeline = _build_pipeline()
    pipeline.fit(X_train, y_train)

    print("[LeadPilot ML] Evaluating on untouched 20% held-out test split...")
    y_test_prob = pipeline.predict_proba(X_test)[:, 1]
    decision_threshold = 0.50
    y_test_pred = (y_test_prob >= decision_threshold).astype(int)

    test_metrics = compute_classification_metrics(
        y_test,
        y_test_pred,
        y_test_prob,
        high_thresh=Config.HIGH_PRIORITY_THRESHOLD,
        med_thresh=Config.MEDIUM_PRIORITY_THRESHOLD,
    )

    print("[LeadPilot ML] Computing held-out permutation importance...")
    perm_importance = compute_permutation_feature_importance(pipeline, X_test, y_test)

    # Also store top encoded Gini feature importances for fine-grained single-prediction explanation
    preprocess = pipeline.named_steps["preprocess"]
    rf_model = pipeline.named_steps["classifier"]
    encoded_names = list(preprocess.get_feature_names_out())
    gini_pairs = sorted(
        [
            {"feature": name, "importance": round(float(imp), 5)}
            for name, imp in zip(encoded_names, rf_model.feature_importances_)
        ],
        key=lambda x: x["importance"],
        reverse=True,
    )

    plot_paths = generate_evaluation_plots(test_metrics, perm_importance, y_test, y_test_prob, plots_dir)

    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, model_path, compress=3)

    metadata: Dict[str, Any] = {
        "model_version": Config.MODEL_VERSION,
        "algorithm": "RandomForestClassifier (Scikit-learn)",
        "trained_at": datetime.now(timezone.utc).isoformat(),
        "dataset_file": "data/bank-full.csv",
        "dataset_stats": dataset_stats,
        "train_samples": int(len(X_train)),
        "test_samples": int(len(X_test)),
        "raw_features": RAW_FEATURE_COLUMNS,
        "excluded_leakage_features": ["duration"],
        "decision_threshold": decision_threshold,
        "thresholds": {
            "medium": Config.MEDIUM_PRIORITY_THRESHOLD,
            "high": Config.HIGH_PRIORITY_THRESHOLD,
        },
        "cv_validation": cv_validation,
        "test_metrics": test_metrics,
        "permutation_importance": perm_importance,
        "top_encoded_importances": gini_pairs[:25],
        "plot_paths": plot_paths,
        "f1_at_cv_optimal_threshold_on_test": round(
            float(f1_score(y_test, (y_test_prob >= cv_optimal_thresh).astype(int))), 4
        ),
    }

    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    write_dataset_report(dataset_stats, BASE_DIR / "docs" / "dataset_report.md")
    write_model_evaluation_report(metadata, BASE_DIR / "docs" / "model_evaluation.md")

    print(
        f"[LeadPilot ML] Done! Test Accuracy={test_metrics['accuracy']}, "
        f"Precision={test_metrics['precision']}, Recall={test_metrics['recall']}, "
        f"F1={test_metrics['f1_score']}, ROC-AUC={test_metrics['roc_auc']}"
    )
    return metadata


if __name__ == "__main__":
    train_and_evaluate()
