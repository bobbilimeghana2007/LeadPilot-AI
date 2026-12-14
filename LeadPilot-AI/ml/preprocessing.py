"""Data inspection, validation, and leakage-safe preprocessing for LeadPilot AI."""
from __future__ import annotations

from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# 15 pre-call input features (explicitly excludes 'duration' to prevent leakage, and target 'y')
RAW_NUMERIC_FEATURES: List[str] = [
    "age",
    "balance",
    "day",
    "campaign",
    "pdays",
    "previous",
]

RAW_CATEGORICAL_FEATURES: List[str] = [
    "job",
    "marital",
    "education",
    "default",
    "housing",
    "loan",
    "contact",
    "month",
    "poutcome",
]

RAW_FEATURE_COLUMNS: List[str] = RAW_NUMERIC_FEATURES + RAW_CATEGORICAL_FEATURES

ENGINEERED_NUMERIC_FEATURES: List[str] = [
    "age",
    "balance",
    "day",
    "campaign",
    "pdays_clean",
    "previous",
    "previously_contacted",
]

CLUSTER_NUMERIC_FEATURES: List[str] = [
    "age",
    "balance",
    "campaign",
    "pdays_clean",
    "previous",
    "previously_contacted",
]

CLUSTER_CATEGORICAL_FEATURES: List[str] = [
    "job",
    "marital",
    "education",
    "default",
    "housing",
    "loan",
    "contact",
    "poutcome",
]

CATEGORICAL_CHOICES: Dict[str, List[str]] = {
    "job": [
        "admin.",
        "blue-collar",
        "entrepreneur",
        "housemaid",
        "management",
        "retired",
        "self-employed",
        "services",
        "student",
        "technician",
        "unemployed",
        "unknown",
    ],
    "marital": ["married", "single", "divorced"],
    "education": ["primary", "secondary", "tertiary", "unknown"],
    "default": ["no", "yes"],
    "housing": ["no", "yes"],
    "loan": ["no", "yes"],
    "contact": ["cellular", "telephone", "unknown"],
    "month": [
        "jan",
        "feb",
        "mar",
        "apr",
        "may",
        "jun",
        "jul",
        "aug",
        "sep",
        "oct",
        "nov",
        "dec",
    ],
    "poutcome": ["unknown", "failure", "other", "success"],
}

NUMERIC_BOUNDS: Dict[str, Tuple[int, int]] = {
    "age": (18, 100),
    "balance": (-50000, 1000000),
    "day": (1, 31),
    "campaign": (1, 100),
    "pdays": (-1, 999),
    "previous": (0, 300),
}

FEATURE_LABELS: Dict[str, str] = {
    "age": "Customer Age",
    "job": "Occupation / Job",
    "marital": "Marital Status",
    "education": "Education Level",
    "default": "Credit in Default",
    "balance": "Average Yearly Balance (EUR)",
    "housing": "Housing Loan",
    "loan": "Personal Loan",
    "contact": "Contact Channel",
    "day": "Last Contact Day of Month",
    "month": "Last Contact Month",
    "campaign": "Contacts in Current Campaign",
    "pdays": "Days Since Previous Contact (-1 or 999 = Never)",
    "previous": "Contacts Before Current Campaign",
    "poutcome": "Previous Campaign Outcome",
    "previously_contacted": "Previously Contacted Flag",
    "pdays_clean": "Days Since Previous Contact (Cleaned)",
}


class BankFeatureEngineer(BaseEstimator, TransformerMixin):
    """Stateless row-wise feature engineering to prevent data leakage.

    - Explicitly drops 'duration' (post-call variable) and 'y' (target) if present.
    - Converts sentinel values pdays == -1 (bank-full.csv) or pdays == 999
      (bank-additional convention) into an explicit binary indicator
      'previously_contacted' and a cleaned numeric column 'pdays_clean' (0 when
      not previously contacted).
    """

    def fit(self, X: pd.DataFrame, y: Any = None) -> "BankFeatureEngineer":
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        df = X.copy() if isinstance(X, pd.DataFrame) else pd.DataFrame(X, columns=RAW_FEATURE_COLUMNS)
        for drop_col in ("duration", "y"):
            if drop_col in df.columns:
                df = df.drop(columns=[drop_col])

        for col in RAW_NUMERIC_FEATURES:
            df[col] = pd.to_numeric(df[col], errors="coerce")

        # Handle both -1 (bank-full.csv) and 999 (bank-additional convention)
        is_uncontacted = df["pdays"].isin([-1, 999]) | df["pdays"].isna()
        df["previously_contacted"] = (~is_uncontacted).astype(int)
        df["pdays_clean"] = np.where(is_uncontacted, 0.0, df["pdays"].astype(float))

        for col in RAW_CATEGORICAL_FEATURES:
            df[col] = df[col].fillna("unknown").astype(str).str.strip().str.lower()

        return df


def build_classification_preprocessor() -> ColumnTransformer:
    """Create ColumnTransformer for Random Forest lead scoring."""
    return ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), ENGINEERED_NUMERIC_FEATURES),
            (
                "cat",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                RAW_CATEGORICAL_FEATURES,
            ),
        ],
        remainder="drop",
        verbose_feature_names_out=True,
    )


def build_clustering_preprocessor() -> ColumnTransformer:
    """Create ColumnTransformer for K-Means customer segmentation."""
    return ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), CLUSTER_NUMERIC_FEATURES),
            (
                "cat",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                CLUSTER_CATEGORICAL_FEATURES,
            ),
        ],
        remainder="drop",
        verbose_feature_names_out=True,
    )


def validate_lead_payload(raw_data: Dict[str, Any]) -> Tuple[Dict[str, Any], List[str]]:
    """Validate and coerce a single lead form/API payload against model schema."""
    cleaned: Dict[str, Any] = {}
    errors: List[str] = []

    for col in RAW_NUMERIC_FEATURES:
        val = raw_data.get(col)
        if val is None or str(val).strip() == "":
            errors.append(f"{FEATURE_LABELS.get(col, col)} is required.")
            continue
        try:
            num = int(float(str(val).strip()))
        except (TypeError, ValueError):
            errors.append(f"{FEATURE_LABELS.get(col, col)} must be a valid integer.")
            continue

        low, high = NUMERIC_BOUNDS[col]
        if num < low or num > high:
            errors.append(f"{FEATURE_LABELS.get(col, col)} must be between {low} and {high}.")
            continue
        cleaned[col] = num

    for col in RAW_CATEGORICAL_FEATURES:
        val = str(raw_data.get(col, "")).strip().lower()
        allowed = CATEGORICAL_CHOICES[col]
        if not val:
            errors.append(f"{FEATURE_LABELS.get(col, col)} is required.")
            continue
        if val not in allowed:
            errors.append(f"Invalid value '{val}' for {FEATURE_LABELS.get(col, col)}.")
            continue
        cleaned[col] = val

    return cleaned, errors


def validate_batch_dataframe(df: pd.DataFrame) -> Tuple[pd.DataFrame, List[str]]:
    """Validate an uploaded CSV DataFrame for batch lead scoring."""
    errors: List[str] = []
    if df.empty:
        return df, ["Uploaded CSV contains no data rows."]

    df = df.copy()
    df.columns = [str(c).strip().lower() for c in df.columns]

    missing_cols = [c for c in RAW_FEATURE_COLUMNS if c not in df.columns]
    if missing_cols:
        errors.append(f"Missing required columns: {', '.join(missing_cols)}")
        return df, errors

    # Strip leakage/target columns if user accidentally included them
    safe_df = df[RAW_FEATURE_COLUMNS].copy()

    for col in RAW_NUMERIC_FEATURES:
        coerced = pd.to_numeric(safe_df[col], errors="coerce")
        if coerced.isna().any():
            bad_count = int(coerced.isna().sum())
            errors.append(f"Column '{col}' contains {bad_count} non-numeric or missing value(s).")
        else:
            low, high = NUMERIC_BOUNDS[col]
            out_of_range = (coerced < low) | (coerced > high)
            if out_of_range.any():
                errors.append(f"Column '{col}' has values outside allowed range [{low}, {high}].")
            safe_df[col] = coerced.astype(int)

    for col in RAW_CATEGORICAL_FEATURES:
        safe_df[col] = safe_df[col].fillna("").astype(str).str.strip().str.lower()
        invalid_vals = set(safe_df[col].unique()) - set(CATEGORICAL_CHOICES[col])
        if invalid_vals:
            sample = ", ".join(sorted(invalid_vals)[:5])
            errors.append(f"Column '{col}' contains unsupported categories: {sample}")

    return safe_df, errors
