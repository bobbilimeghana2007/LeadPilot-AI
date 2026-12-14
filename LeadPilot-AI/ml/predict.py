"""Runtime inference module for LeadPilot AI (single & batch lead scoring + segmentation)."""
from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, List

import joblib
import pandas as pd

from config import Config
from ml.nlp_assistant import generate_followup_recommendations
from ml.preprocessing import FEATURE_LABELS, RAW_FEATURE_COLUMNS, BankFeatureEngineer


@lru_cache(maxsize=1)
def load_prediction_artifacts(
    model_path: str = Config.PREDICTION_MODEL_PATH,
    metadata_path: str = Config.MODEL_METADATA_PATH,
) -> tuple[Any, Dict[str, Any]]:
    """Load fitted Random Forest pipeline and its evaluation metadata."""
    m_path = Path(model_path)
    if not m_path.exists():
        raise FileNotFoundError(
            f"Prediction model artifact not found at '{m_path}'. Run 'python ml/train_model.py' first."
        )
    pipeline = joblib.load(m_path)
    meta: Dict[str, Any] = {}
    meta_file = Path(metadata_path)
    if meta_file.exists():
        meta = json.loads(meta_file.read_text(encoding="utf-8"))
    return pipeline, meta


@lru_cache(maxsize=1)
def load_segmentation_artifacts(
    model_path: str = Config.SEGMENTATION_MODEL_PATH,
    metadata_path: str = Config.SEGMENTATION_METADATA_PATH,
) -> tuple[Any, Dict[str, Any]]:
    """Load fitted K-Means pipeline and cluster profiles."""
    m_path = Path(model_path)
    if not m_path.exists():
        raise FileNotFoundError(
            f"Segmentation model artifact not found at '{m_path}'. Run 'python ml/customer_segmentation.py' first."
        )
    pipeline = joblib.load(m_path)
    meta: Dict[str, Any] = {}
    meta_file = Path(metadata_path)
    if meta_file.exists():
        meta = json.loads(meta_file.read_text(encoding="utf-8"))
    return pipeline, meta


def classify_priority(probability: float) -> str:
    """Map positive-response probability to High, Medium, or Low priority."""
    if probability >= Config.HIGH_PRIORITY_THRESHOLD:
        return "High"
    if probability >= Config.MEDIUM_PRIORITY_THRESHOLD:
        return "Medium"
    return "Low"


def _build_lead_insights(
    lead_data: Dict[str, Any],
    probability: float,
    priority: str,
    model_meta: Dict[str, Any],
) -> List[Dict[str, str]]:
    """Produce transparent, data-grounded insights explaining lead factors."""
    insights: List[Dict[str, str]] = []
    top_drivers = model_meta.get("permutation_importance", [])[:5]
    driver_map = {d["feature"]: d["importance_mean"] for d in top_drivers}

    poutcome = str(lead_data.get("poutcome", "unknown")).lower()
    contact = str(lead_data.get("contact", "unknown")).lower()
    month = str(lead_data.get("month", "may")).lower()
    housing = str(lead_data.get("housing", "no")).lower()
    balance = float(lead_data.get("balance", 0))
    campaign = int(lead_data.get("campaign", 1))
    pdays = int(lead_data.get("pdays", -1))

    if poutcome == "success":
        insights.append(
            {
                "factor": "Previous Campaign Outcome: Success",
                "impact": "Strong Positive Signal",
                "detail": "Prior campaign conversion is one of the highest-impact pre-call predictors in the UCI dataset.",
            }
        )
    elif pdays not in (-1, 999):
        insights.append(
            {
                "factor": f"Previously Contacted ({pdays} days ago)",
                "impact": "Positive Engagement Context",
                "detail": "Lead has prior campaign history, giving advisors context to personalize outreach.",
            }
        )

    if contact == "cellular":
        insights.append(
            {
                "factor": "Contact Channel: Cellular",
                "impact": "Favorable Reachability",
                "detail": "Cellular contact historically achieves stronger response rates than unknown channels.",
            }
        )
    elif contact == "unknown":
        insights.append(
            {
                "factor": "Contact Channel: Unknown",
                "impact": "Lower Visibility",
                "detail": "Missing direct contact channel reduces predicted conversion propensity.",
            }
        )

    if month in {"mar", "sep", "oct", "dec"}:
        insights.append(
            {
                "factor": f"Seasonal Timing ({month.upper()})",
                "impact": "Historically Higher Conversion Window",
                "detail": f"Contacts in {month.upper()} showed elevated subscription rates in the training data.",
            }
        )

    if housing == "yes":
        insights.append(
            {
                "factor": "Active Housing Loan",
                "impact": "Liquidity Consideration",
                "detail": "Leads with existing housing loans tend to allocate less idle liquidity to term deposits.",
            }
        )
    elif balance >= 2000:
        insights.append(
            {
                "factor": f"Healthy Balance (EUR {balance:,.0f})",
                "impact": "Positive Capacity Signal",
                "detail": "Higher average yearly balance supports capacity for savings/term-deposit products.",
            }
        )

    if campaign >= 4:
        insights.append(
            {
                "factor": f"High Campaign Frequency ({campaign} contacts)",
                "impact": "Diminishing Returns Risk",
                "detail": "Repeated outreach in the current campaign correlates with lower incremental conversion.",
            }
        )

    # Always include top global model driver reference
    if driver_map and len(insights) < 4:
        top_feat = top_drivers[0]
        feat_key = top_feat["feature"]
        insights.append(
            {
                "factor": f"Global Top Driver: {FEATURE_LABELS.get(feat_key, feat_key)}",
                "impact": f"Permutation ΔAUC = {top_feat['importance_mean']:.4f}",
                "detail": f"Current lead value for {feat_key}: '{lead_data.get(feat_key)}'.",
            }
        )

    return insights[:5]


def predict_single_lead(lead_data: Dict[str, Any]) -> Dict[str, Any]:
    """Run Random Forest scoring, K-Means segmentation, insights, and follow-up suggestions."""
    rf_pipeline, rf_meta = load_prediction_artifacts()
    row_df = pd.DataFrame([{col: lead_data[col] for col in RAW_FEATURE_COLUMNS}])

    prob_yes = float(rf_pipeline.predict_proba(row_df)[0, 1])
    pred_class = 1 if prob_yes >= rf_meta.get("decision_threshold", 0.5) else 0
    priority = classify_priority(prob_yes)

    segment_info: Dict[str, Any] | None = None
    try:
        km_pipeline, km_meta = load_segmentation_artifacts()
        cluster_id = int(km_pipeline.predict(row_df)[0])
        clusters = km_meta.get("clusters", [])
        match = next((c for c in clusters if c["cluster_id"] == cluster_id), None)
        if match:
            segment_info = match
        else:
            segment_info = {"cluster_id": cluster_id, "label": f"Cluster {cluster_id}", "description": ""}
    except FileNotFoundError:
        segment_info = None

    insights = _build_lead_insights(lead_data, prob_yes, priority, rf_meta)
    followup = generate_followup_recommendations(lead_data, prob_yes, priority, segment_info)

    return {
        "predicted_class": pred_class,
        "predicted_label": "Yes (Likely Positive)" if pred_class == 1 else "No (Unlikely)",
        "positive_probability": round(prob_yes, 4),
        "positive_probability_pct": round(prob_yes * 100.0, 2),
        "priority": priority,
        "model_version": rf_meta.get("model_version", Config.MODEL_VERSION),
        "segment": segment_info,
        "insights": insights,
        "followup": followup,
        "disclaimer": (
            "Probability estimates are generated by a Random Forest trained on UCI Bank Marketing "
            "(term-deposit subscription proxy) and do not guarantee actual conversion."
        ),
    }


def predict_batch_leads(df: pd.DataFrame) -> pd.DataFrame:
    """Run batch scoring and segmentation on a validated DataFrame."""
    rf_pipeline, rf_meta = load_prediction_artifacts()
    features_df = df[RAW_FEATURE_COLUMNS].copy()
    probs = rf_pipeline.predict_proba(features_df)[:, 1]
    threshold = float(rf_meta.get("decision_threshold", 0.5))

    result_df = features_df.copy()
    result_df["positive_probability"] = [round(float(p), 4) for p in probs]
    result_df["positive_probability_pct"] = [round(float(p) * 100.0, 2) for p in probs]
    result_df["predicted_class"] = ["yes" if p >= threshold else "no" for p in probs]
    result_df["priority"] = [classify_priority(float(p)) for p in probs]

    try:
        km_pipeline, km_meta = load_segmentation_artifacts()
        cluster_ids = km_pipeline.predict(features_df)
        label_map = {c["cluster_id"]: c["label"] for c in km_meta.get("clusters", [])}
        result_df["cluster_id"] = [int(cid) for cid in cluster_ids]
        result_df["segment_label"] = [label_map.get(int(cid), f"Cluster {int(cid)}") for cid in cluster_ids]
    except FileNotFoundError:
        result_df["cluster_id"] = -1
        result_df["segment_label"] = "Unavailable"

    return result_df
