"""K-Means customer segmentation with silhouette analysis, PCA visualization, and data-driven profiles."""
from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
from sklearn.pipeline import Pipeline

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from config import Config
from ml.evaluate import _apply_dark_plot_style
from ml.preprocessing import (
    RAW_FEATURE_COLUMNS,
    BankFeatureEngineer,
    build_clustering_preprocessor,
)


def _describe_cluster(stats: Dict[str, Any], global_stats: Dict[str, float]) -> Dict[str, str]:
    """Derive truthful segment title and description strictly from cluster statistics."""
    tags: List[str] = []

    if stats["previously_contacted_pct"] >= max(45.0, global_stats["previously_contacted_pct"] * 1.8):
        if stats["poutcome_success_pct"] >= 15.0:
            name = "Warm Re-Engagement Prospects"
            tags.append("Previously contacted with notable prior campaign success")
        else:
            name = "Previously Contacted Follow-Up Group"
            tags.append("High share of prior campaign touchpoints")
    elif stats["median_balance"] >= global_stats["median_balance"] * 1.8 or stats["mean_balance"] >= global_stats["mean_balance"] * 1.6:
        name = "Affluent High-Balance Customers"
        tags.append("Above-average account balances")
    elif stats["mean_campaign"] >= global_stats["mean_campaign"] * 1.35:
        name = "High-Touch Active Campaign Leads"
        tags.append("Higher number of contact attempts in current campaign")
    elif stats["housing_loan_pct"] >= global_stats["housing_loan_pct"] + 12.0:
        name = "Mortgage-Holding Mid-Career Segment"
        tags.append("Predominantly holds housing loans")
    elif stats["mean_age"] <= global_stats["mean_age"] - 4.0:
        name = "Younger Digital-Channel Prospects"
        tags.append("Younger average age profile")
    elif stats["mean_age"] >= global_stats["mean_age"] + 5.0:
        name = "Established Senior & Mature Clients"
        tags.append("Older age demographic")
    else:
        name = "Core Broad-Market Segment"
        tags.append("Balanced demographic and campaign characteristics")

    if stats["cellular_pct"] >= global_stats["cellular_pct"] + 10.0:
        tags.append("strongly reachable via cellular")
    elif stats["cellular_pct"] <= global_stats["cellular_pct"] - 15.0:
        tags.append("lower cellular contact coverage")

    if stats["housing_loan_pct"] <= global_stats["housing_loan_pct"] - 12.0:
        tags.append("lower housing-loan burden")

    summary = (
        f"Cluster #{stats['cluster_id']} ({stats['size']:,} leads, {stats['share_pct']:.1f}% of dataset): "
        f"mean age {stats['mean_age']:.1f}, median balance EUR {stats['median_balance']:,.0f}, "
        f"{stats['previously_contacted_pct']:.1f}% previously contacted, "
        f"avg {stats['mean_campaign']:.2f} campaign contacts. Traits: {', '.join(tags)}."
    )
    return {"label": name, "description": summary}


def train_segmentation(
    data_path: Path | None = None,
    model_path: Path | None = None,
    metadata_path: Path | None = None,
    plots_dir: Path | None = None,
) -> Dict[str, Any]:
    """Train K-Means clustering pipeline, evaluate silhouette scores, and export profiles."""
    data_path = Path(data_path or Config.DATA_PATH)
    model_path = Path(model_path or Config.SEGMENTATION_MODEL_PATH)
    metadata_path = Path(metadata_path or Config.SEGMENTATION_METADATA_PATH)
    plots_dir = Path(plots_dir or Config.ML_PLOTS_DIR)
    plots_dir.mkdir(parents=True, exist_ok=True)

    if not data_path.exists():
        raise FileNotFoundError(
            f"Dataset file not found at '{data_path}'. Please place UCI bank-full.csv at data/bank-full.csv."
        )

    print(f"[LeadPilot Segmentation] Loading dataset from {data_path} ...")
    df = pd.read_csv(data_path, sep=";")
    X = df[RAW_FEATURE_COLUMNS].copy()
    y_binary = (df["y"].astype(str).str.strip().str.lower() == "yes").astype(int)

    prep_pipeline = Pipeline(
        steps=[
            ("engineer", BankFeatureEngineer()),
            ("preprocess", build_clustering_preprocessor()),
        ]
    )
    X_transformed = prep_pipeline.fit_transform(X)

    # Reproducible sample for silhouette sweep across k=2..6
    rng = np.random.RandomState(42)
    sample_size = min(8000, len(X_transformed))
    sample_idx = rng.choice(len(X_transformed), size=sample_size, replace=False)
    X_sample = X_transformed[sample_idx]

    silhouette_results: List[Dict[str, Any]] = []
    print("[LeadPilot Segmentation] Running silhouette analysis for k=2..6 ...")
    for k in range(2, 7):
        km = KMeans(n_clusters=k, random_state=42, n_init=10)
        labels_sample = km.fit_predict(X_sample)
        score = float(silhouette_score(X_sample, labels_sample))
        silhouette_results.append(
            {"k": k, "silhouette_score": round(score, 4), "inertia": round(float(km.inertia_), 1)}
        )
        print(f"  k={k}: silhouette={score:.4f}")

    # Select optimal k among k >= 3 for multi-segment business actionability, while reporting k=2..6 honestly
    multi_candidates = [item for item in silhouette_results if item["k"] >= 3]
    best_candidate = max(multi_candidates, key=lambda item: item["silhouette_score"])
    best_k = int(best_candidate["k"])
    print(f"[LeadPilot Segmentation] Selected k={best_k} (highest multi-segment silhouette={best_candidate['silhouette_score']})")

    full_pipeline = Pipeline(
        steps=[
            ("engineer", BankFeatureEngineer()),
            ("preprocess", build_clustering_preprocessor()),
            ("kmeans", KMeans(n_clusters=best_k, random_state=42, n_init=10)),
        ]
    )
    cluster_labels = full_pipeline.fit_predict(X)
    final_silhouette = float(silhouette_score(X_sample, cluster_labels[sample_idx]))

    # Compute cluster summaries
    engineered_df = BankFeatureEngineer().transform(X)
    engineered_df["cluster"] = cluster_labels
    engineered_df["y_bin"] = y_binary.values

    global_stats = {
        "mean_age": float(engineered_df["age"].mean()),
        "mean_balance": float(engineered_df["balance"].mean()),
        "median_balance": float(engineered_df["balance"].median()),
        "mean_campaign": float(engineered_df["campaign"].mean()),
        "previously_contacted_pct": float(100.0 * engineered_df["previously_contacted"].mean()),
        "housing_loan_pct": float(100.0 * (engineered_df["housing"] == "yes").mean()),
        "cellular_pct": float(100.0 * (engineered_df["contact"] == "cellular").mean()),
        "observed_yes_rate_pct": float(100.0 * engineered_df["y_bin"].mean()),
    }

    clusters_meta: List[Dict[str, Any]] = []
    seen_names: Dict[str, int] = {}
    for cid in range(best_k):
        sub = engineered_df[engineered_df["cluster"] == cid]
        size = int(len(sub))
        top_job = str(sub["job"].mode().iloc[0]) if size > 0 else "unknown"
        top_marital = str(sub["marital"].mode().iloc[0]) if size > 0 else "unknown"
        top_education = str(sub["education"].mode().iloc[0]) if size > 0 else "unknown"

        stats = {
            "cluster_id": cid,
            "size": size,
            "share_pct": round(100.0 * size / len(engineered_df), 2),
            "mean_age": round(float(sub["age"].mean()), 1),
            "mean_balance": round(float(sub["balance"].mean()), 2),
            "median_balance": round(float(sub["balance"].median()), 2),
            "mean_campaign": round(float(sub["campaign"].mean()), 2),
            "mean_previous": round(float(sub["previous"].mean()), 2),
            "previously_contacted_pct": round(100.0 * float(sub["previously_contacted"].mean()), 1),
            "housing_loan_pct": round(100.0 * float((sub["housing"] == "yes").mean()), 1),
            "personal_loan_pct": round(100.0 * float((sub["loan"] == "yes").mean()), 1),
            "cellular_pct": round(100.0 * float((sub["contact"] == "cellular").mean()), 1),
            "poutcome_success_pct": round(100.0 * float((sub["poutcome"] == "success").mean()), 1),
            "observed_yes_rate_pct": round(100.0 * float(sub["y_bin"].mean()), 2),
            "dominant_job": top_job,
            "dominant_marital": top_marital,
            "dominant_education": top_education,
        }
        desc = _describe_cluster(stats, global_stats)
        base_label = desc["label"]
        if base_label in seen_names:
            seen_names[base_label] += 1
            stats["label"] = f"{base_label} ({seen_names[base_label]})"
        else:
            seen_names[base_label] = 1
            stats["label"] = base_label
        stats["description"] = desc["description"]
        clusters_meta.append(stats)

    # Generate plots
    _apply_dark_plot_style()

    # 1. Silhouette scores plot
    fig, ax = plt.subplots(figsize=(6.2, 4.4), dpi=150)
    ks = [s["k"] for s in silhouette_results]
    vals = [s["silhouette_score"] for s in silhouette_results]
    ax.plot(ks, vals, marker="o", color="#22d3ee", lw=2.5, markersize=8)
    ax.axvline(best_k, color="#f59e0b", linestyle="--", lw=1.5, label=f"Selected k = {best_k}")
    ax.set_xticks(ks)
    ax.set_xlabel("Number of Clusters (k)")
    ax.set_ylabel("Silhouette Score (8,000-row sample)")
    ax.set_title("K-Means Silhouette Analysis", pad=12, fontweight="bold")
    ax.grid(True)
    ax.legend(frameon=True, facecolor="#0f172a", edgecolor="#334155")
    fig.tight_layout()
    fig.savefig(plots_dir / "silhouette_scores.png", facecolor=fig.get_facecolor())
    plt.close(fig)

    # 2. Cluster sizes & observed response rate plot
    fig, ax = plt.subplots(figsize=(7.0, 4.6), dpi=150)
    c_names = [f"C{c['cluster_id']}: {c['label'][:24]}" for c in clusters_meta]
    c_sizes = [c["size"] for c in clusters_meta]
    palette = ["#38bdf8", "#22d3ee", "#818cf8", "#34d399", "#fbbf24", "#f472b6"][:best_k]
    bars = ax.bar(c_names, c_sizes, color=palette, edgecolor="#0f172a")
    ax.set_ylabel("Customer Count")
    ax.set_title("Customer Segment Distribution (Full Dataset)", pad=12, fontweight="bold")
    ax.grid(True, axis="y")
    plt.xticks(rotation=15, ha="right", fontsize=8.5)
    for bar, c in zip(bars, clusters_meta):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 300,
            f"{c['size']:,}\n({c['share_pct']:.1f}%)",
            ha="center",
            va="bottom",
            fontsize=8.5,
            color="#e2e8f0",
        )
    ax.set_ylim(0, max(c_sizes) * 1.18)
    fig.tight_layout()
    fig.savefig(plots_dir / "cluster_sizes.png", facecolor=fig.get_facecolor())
    plt.close(fig)

    # 3. PCA 2D scatter plot on reproducible 2500-row sample
    pca = PCA(n_components=2, random_state=42)
    X_full_scaled = full_pipeline.named_steps["preprocess"].transform(
        full_pipeline.named_steps["engineer"].transform(X)
    )
    pca_idx = rng.choice(len(X_full_scaled), size=min(2500, len(X_full_scaled)), replace=False)
    coords = pca.fit_transform(X_full_scaled[pca_idx])
    sample_clusters = cluster_labels[pca_idx]

    fig, ax = plt.subplots(figsize=(6.8, 5.0), dpi=150)
    for cid in range(best_k):
        mask = sample_clusters == cid
        ax.scatter(
            coords[mask, 0],
            coords[mask, 1],
            s=16,
            alpha=0.68,
            color=palette[cid],
            label=f"C{cid}: {clusters_meta[cid]['label'][:26]}",
        )
    ax.set_xlabel(f"PCA Component 1 ({pca.explained_variance_ratio_[0]*100:.1f}% var)")
    ax.set_ylabel(f"PCA Component 2 ({pca.explained_variance_ratio_[1]*100:.1f}% var)")
    ax.set_title("K-Means Cluster Separation (2D PCA Projection)", pad=12, fontweight="bold")
    ax.grid(True)
    ax.legend(loc="best", fontsize=8, frameon=True, facecolor="#0f172a", edgecolor="#334155")
    fig.tight_layout()
    fig.savefig(plots_dir / "cluster_pca.png", facecolor=fig.get_facecolor())
    plt.close(fig)

    # Save artifacts
    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(full_pipeline, model_path, compress=3)

    seg_metadata: Dict[str, Any] = {
        "algorithm": "KMeans (Scikit-learn)",
        "trained_at": datetime.now(timezone.utc).isoformat(),
        "n_clusters": best_k,
        "total_records": int(len(df)),
        "silhouette_score_sample": round(final_silhouette, 4),
        "silhouette_sweep": silhouette_results,
        "pca_explained_variance_pct": [
            round(float(pca.explained_variance_ratio_[0] * 100), 2),
            round(float(pca.explained_variance_ratio_[1] * 100), 2),
        ],
        "global_stats": {k: round(v, 2) for k, v in global_stats.items()},
        "clusters": clusters_meta,
        "plot_paths": {
            "silhouette_scores": "images/ml/silhouette_scores.png",
            "cluster_sizes": "images/ml/cluster_sizes.png",
            "cluster_pca": "images/ml/cluster_pca.png",
        },
    }
    metadata_path.write_text(json.dumps(seg_metadata, indent=2), encoding="utf-8")
    print(f"[LeadPilot Segmentation] Saved model & metadata (k={best_k}, silhouette={final_silhouette:.4f})")
    return seg_metadata


if __name__ == "__main__":
    train_segmentation()
