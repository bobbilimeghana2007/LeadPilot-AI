"""Automated tests for LeadPilot AI ML pipelines, preprocessing, and NLP assistant."""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from config import Config
from ml.nlp_assistant import generate_marketing_content, recommend_templates_tfidf
from ml.predict import predict_batch_leads, predict_single_lead
from ml.preprocessing import (
    RAW_FEATURE_COLUMNS,
    BankFeatureEngineer,
    validate_batch_dataframe,
    validate_lead_payload,
)


def test_dataset_exists_and_schema():
    data_path = Path(Config.DATA_PATH)
    assert data_path.exists(), "UCI bank-full.csv must exist at data/bank-full.csv"
    df = pd.read_csv(data_path, sep=";", nrows=50)
    assert len(df.columns) == 17
    for col in RAW_FEATURE_COLUMNS:
        assert col in df.columns


def test_feature_engineer_excludes_duration_and_handles_pdays():
    df = pd.DataFrame(
        [
            {
                "age": 35,
                "job": "management",
                "marital": "single",
                "education": "tertiary",
                "default": "no",
                "balance": 1500,
                "housing": "no",
                "loan": "no",
                "contact": "cellular",
                "day": 12,
                "month": "may",
                "duration": 9999,
                "campaign": 1,
                "pdays": -1,
                "previous": 0,
                "poutcome": "unknown",
                "y": "yes",
            },
            {
                "age": 48,
                "job": "technician",
                "marital": "married",
                "education": "secondary",
                "default": "no",
                "balance": 2400,
                "housing": "yes",
                "loan": "no",
                "contact": "cellular",
                "day": 20,
                "month": "oct",
                "duration": 120,
                "campaign": 2,
                "pdays": 999,
                "previous": 0,
                "poutcome": "unknown",
                "y": "no",
            },
            {
                "age": 52,
                "job": "retired",
                "marital": "married",
                "education": "tertiary",
                "default": "no",
                "balance": 5000,
                "housing": "no",
                "loan": "no",
                "contact": "cellular",
                "day": 10,
                "month": "mar",
                "duration": 300,
                "campaign": 1,
                "pdays": 92,
                "previous": 2,
                "poutcome": "success",
                "y": "yes",
            },
        ]
    )
    transformed = BankFeatureEngineer().transform(df)
    assert "duration" not in transformed.columns
    assert "y" not in transformed.columns
    assert transformed["previously_contacted"].tolist() == [0, 0, 1]
    assert transformed["pdays_clean"].tolist() == [0.0, 0.0, 92.0]


def test_single_and_batch_prediction_with_saved_models():
    sample = {
        "age": 44,
        "job": "management",
        "marital": "married",
        "education": "tertiary",
        "default": "no",
        "balance": 3200,
        "housing": "no",
        "loan": "no",
        "contact": "cellular",
        "day": 15,
        "month": "mar",
        "campaign": 1,
        "pdays": 90,
        "previous": 2,
        "poutcome": "success",
    }
    cleaned, errors = validate_lead_payload(sample)
    assert errors == []

    res = predict_single_lead(cleaned)
    assert 0.0 <= res["positive_probability"] <= 1.0
    assert res["priority"] in {"High", "Medium", "Low"}
    assert res["segment"] is not None
    assert len(res["insights"]) >= 1
    assert len(res["followup"]["suggestions"]) >= 1

    batch_df = pd.DataFrame([cleaned, {**cleaned, "poutcome": "unknown", "pdays": -1, "previous": 0, "month": "may", "campaign": 8}])
    safe_df, batch_errors = validate_batch_dataframe(batch_df)
    assert batch_errors == []
    scored = predict_batch_leads(safe_df)
    assert len(scored) == 2
    assert set(["positive_probability", "priority", "segment_label"]).issubset(scored.columns)


def test_nlp_tfidf_and_marketing_generator():
    matches = recommend_templates_tfidf("high balance management retirement savings", top_k=2)
    assert len(matches) == 2
    assert matches[0]["similarity_score"] >= matches[1]["similarity_score"]

    content = generate_marketing_content(
        purpose="Term Deposit Growth",
        target_audience="Affluent Professionals",
        product_service="Fixed-Rate Deposit",
        tone="professional",
    )
    assert "Fixed-Rate Deposit" in content["outputs"]["marketing_email"]["body"]
    assert "No External LLM API" in content["generation_mode"]
