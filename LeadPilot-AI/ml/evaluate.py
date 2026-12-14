"""Evaluation metrics, permutation importance, and visualization generators for LeadPilot AI."""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.inspection import permutation_importance
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)

from ml.preprocessing import FEATURE_LABELS


def _apply_dark_plot_style() -> None:
    plt.rcParams.update(
        {
            "figure.facecolor": "#0f172a",
            "axes.facecolor": "#1e293b",
            "axes.edgecolor": "#334155",
            "axes.labelcolor": "#e2e8f0",
            "xtick.color": "#94a3b8",
            "ytick.color": "#94a3b8",
            "text.color": "#f8fafc",
            "grid.color": "#334155",
            "grid.linestyle": "--",
            "grid.alpha": 0.5,
            "font.size": 10,
        }
    )


def compute_classification_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_prob: np.ndarray,
    high_thresh: float = 0.65,
    med_thresh: float = 0.35,
) -> Dict[str, Any]:
    """Compute held-out evaluation metrics and priority-bucket lift statistics."""
    cm = confusion_matrix(y_true, y_pred)
    tn, fp, fn, tp = [int(x) for x in cm.ravel()]

    report_dict = classification_report(
        y_true, y_pred, target_names=["No (0)", "Yes (1)"], output_dict=True, zero_division=0
    )
    report_text = classification_report(
        y_true, y_pred, target_names=["No (0)", "Yes (1)"], zero_division=0
    )

    fpr, tpr, _ = roc_curve(y_true, y_prob)
    precision_pts, recall_pts, _ = precision_recall_curve(y_true, y_prob)

    # Downsample curve points for compact JSON storage (for Chart.js interactive rendering)
    roc_step = max(1, len(fpr) // 60)
    pr_step = max(1, len(precision_pts) // 60)

    # Evaluate priority buckets on held-out data (without tuning thresholds on test set)
    tiers = []
    for name, cond in [
        ("High", y_prob >= high_thresh),
        ("Medium", (y_prob >= med_thresh) & (y_prob < high_thresh)),
        ("Low", y_prob < med_thresh),
    ]:
        count = int(cond.sum())
        positives = int(y_true[cond].sum()) if count > 0 else 0
        rate = float(positives / count) if count > 0 else 0.0
        tiers.append(
            {
                "tier": name,
                "count": count,
                "share_pct": round(100.0 * count / len(y_true), 2),
                "actual_positives": positives,
                "actual_conversion_rate_pct": round(100.0 * rate, 2),
            }
        )

    return {
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        "f1_score": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
        "roc_auc": round(float(roc_auc_score(y_true, y_prob)), 4),
        "pr_auc": round(float(average_precision_score(y_true, y_prob)), 4),
        "confusion_matrix": {"tn": tn, "fp": fp, "fn": fn, "tp": tp, "matrix": cm.tolist()},
        "classification_report": report_dict,
        "classification_report_text": report_text,
        "tier_calibration": tiers,
        "roc_curve": {
            "fpr": [round(float(x), 4) for x in fpr[::roc_step]] + [1.0],
            "tpr": [round(float(x), 4) for x in tpr[::roc_step]] + [1.0],
        },
        "pr_curve": {
            "recall": [round(float(x), 4) for x in recall_pts[::pr_step]],
            "precision": [round(float(x), 4) for x in precision_pts[::pr_step]],
        },
    }


def compute_permutation_feature_importance(
    pipeline: Any,
    X_test: pd.DataFrame,
    y_test: np.ndarray,
    n_repeats: int = 8,
    random_state: int = 42,
) -> List[Dict[str, Any]]:
    """Compute held-out permutation importance over raw pre-call input columns."""
    perm = permutation_importance(
        pipeline,
        X_test,
        y_test,
        scoring="roc_auc",
        n_repeats=n_repeats,
        random_state=random_state,
        n_jobs=-1,
    )
    items: List[Dict[str, Any]] = []
    for idx, col in enumerate(X_test.columns):
        items.append(
            {
                "feature": col,
                "label": FEATURE_LABELS.get(col, col),
                "importance_mean": round(float(perm.importances_mean[idx]), 5),
                "importance_std": round(float(perm.importances_std[idx]), 5),
            }
        )
    items.sort(key=lambda x: x["importance_mean"], reverse=True)
    return items


def generate_evaluation_plots(
    metrics: Dict[str, Any],
    perm_importance: List[Dict[str, Any]],
    y_true: np.ndarray,
    y_prob: np.ndarray,
    output_dir: Path,
) -> Dict[str, str]:
    """Generate and save Matplotlib/Seaborn evaluation charts."""
    output_dir.mkdir(parents=True, exist_ok=True)
    _apply_dark_plot_style()
    saved_files: Dict[str, str] = {}

    # 1. Confusion Matrix
    cm = np.array(metrics["confusion_matrix"]["matrix"])
    fig, ax = plt.subplots(figsize=(6, 4.8), dpi=150)
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        cbar=False,
        xticklabels=["Predicted No", "Predicted Yes"],
        yticklabels=["Actual No", "Actual Yes"],
        ax=ax,
        annot_kws={"size": 12, "weight": "bold"},
    )
    ax.set_title("Random Forest Confusion Matrix (Held-Out Test Set)", pad=12, fontweight="bold")
    fig.tight_layout()
    cm_path = output_dir / "confusion_matrix.png"
    fig.savefig(cm_path, facecolor=fig.get_facecolor())
    plt.close(fig)
    saved_files["confusion_matrix"] = "images/ml/confusion_matrix.png"

    # 2. ROC Curve
    fpr, tpr, _ = roc_curve(y_true, y_prob)
    fig, ax = plt.subplots(figsize=(6.4, 4.8), dpi=150)
    ax.plot(fpr, tpr, color="#38bdf8", lw=2.5, label=f"Random Forest (ROC-AUC = {metrics['roc_auc']:.4f})")
    ax.plot([0, 1], [0, 1], color="#64748b", linestyle="--", lw=1.5, label="Random Baseline (0.50)")
    ax.fill_between(fpr, tpr, alpha=0.15, color="#38bdf8")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("ROC Curve — Pre-Call Lead Scoring", pad=12, fontweight="bold")
    ax.grid(True)
    ax.legend(loc="lower right", frameon=True, facecolor="#0f172a", edgecolor="#334155")
    fig.tight_layout()
    roc_path = output_dir / "roc_curve.png"
    fig.savefig(roc_path, facecolor=fig.get_facecolor())
    plt.close(fig)
    saved_files["roc_curve"] = "images/ml/roc_curve.png"

    # 3. Precision-Recall Curve
    prec, rec, _ = precision_recall_curve(y_true, y_prob)
    baseline = float(np.mean(y_true))
    fig, ax = plt.subplots(figsize=(6.4, 4.8), dpi=150)
    ax.plot(rec, prec, color="#22d3ee", lw=2.5, label=f"Random Forest (PR-AUC = {metrics['pr_auc']:.4f})")
    ax.axhline(baseline, color="#f59e0b", linestyle="--", lw=1.5, label=f"Positive Base Rate ({baseline:.3f})")
    ax.fill_between(rec, prec, alpha=0.15, color="#22d3ee")
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title("Precision-Recall Curve (Held-Out Test Set)", pad=12, fontweight="bold")
    ax.grid(True)
    ax.legend(loc="upper right", frameon=True, facecolor="#0f172a", edgecolor="#334155")
    fig.tight_layout()
    pr_path = output_dir / "pr_curve.png"
    fig.savefig(pr_path, facecolor=fig.get_facecolor())
    plt.close(fig)
    saved_files["pr_curve"] = "images/ml/pr_curve.png"

    # 4. Permutation Importance
    top_feats = perm_importance[:12][::-1]
    labels = [item["label"] for item in top_feats]
    means = [item["importance_mean"] for item in top_feats]
    stds = [item["importance_std"] for item in top_feats]

    fig, ax = plt.subplots(figsize=(7.6, 5.2), dpi=150)
    bars = ax.barh(labels, means, xerr=stds, color="#38bdf8", edgecolor="#0284c7", alpha=0.9, ecolor="#94a3b8")
    ax.set_xlabel("Mean Decrease in ROC-AUC (Permutation Importance)")
    ax.set_title("Top Pre-Call Drivers (Held-Out Permutation Importance)", pad=12, fontweight="bold")
    ax.grid(True, axis="x")
    for bar, val in zip(bars, means):
        ax.text(
            max(val, 0) + 0.0015,
            bar.get_y() + bar.get_height() / 2,
            f"{val:.4f}",
            va="center",
            fontsize=8.5,
            color="#e2e8f0",
        )
    fig.tight_layout()
    fi_path = output_dir / "feature_importance.png"
    fig.savefig(fi_path, facecolor=fig.get_facecolor())
    plt.close(fig)
    saved_files["feature_importance"] = "images/ml/feature_importance.png"

    return saved_files
