"""Configuration settings for LeadPilot AI."""
import os
from datetime import timedelta
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent


def _env_bool(name: str, default: bool = False) -> bool:
    val = os.environ.get(name)
    if val is None:
        return default
    return val.strip().lower() in {"1", "true", "yes", "on"}


class Config:
    """Base configuration loaded from environment variables with safe defaults."""

    APP_NAME = "LeadPilot AI"
    APP_SUBTITLE = "Intelligent Lead Scoring & Business Growth Automation Platform"
    MODEL_VERSION = "rf-bank-v1.0"

    SECRET_KEY = os.environ.get("SECRET_KEY") or os.urandom(32).hex()

    # Database
    INSTANCE_DIR = BASE_DIR / "instance"
    SQLALCHEMY_DATABASE_URI = os.environ.get(
        "DATABASE_URL",
        f"sqlite:///{(INSTANCE_DIR / 'leadpilot.db').as_posix()}",
    )
    SQLALCHEMY_TRACK_MODIFICATIONS = False

    # Session & Cookie Security
    SESSION_COOKIE_HTTPONLY = True
    SESSION_COOKIE_SAMESITE = "Lax"
    SESSION_COOKIE_SECURE = _env_bool("SESSION_COOKIE_SECURE", False)
    PERMANENT_SESSION_LIFETIME = timedelta(hours=12)
    REMEMBER_COOKIE_HTTPONLY = True
    REMEMBER_COOKIE_SAMESITE = "Lax"

    # File Upload Security
    MAX_CONTENT_LENGTH = 5 * 1024 * 1024  # 5 MB max upload
    UPLOAD_FOLDER = str(BASE_DIR / "uploads")
    ALLOWED_EXTENSIONS = {"csv"}

    # ML Artifacts
    DATA_PATH = str(BASE_DIR / "data" / "bank-full.csv")
    MODELS_DIR = str(BASE_DIR / "models")
    PREDICTION_MODEL_PATH = str(BASE_DIR / "models" / "lead_prediction_pipeline.joblib")
    SEGMENTATION_MODEL_PATH = str(BASE_DIR / "models" / "customer_segmentation_pipeline.joblib")
    MODEL_METADATA_PATH = str(BASE_DIR / "models" / "model_metadata.json")
    SEGMENTATION_METADATA_PATH = str(BASE_DIR / "models" / "segmentation_metadata.json")
    ML_PLOTS_DIR = str(BASE_DIR / "static" / "images" / "ml")

    # Priority probability thresholds (validated on CV training folds, never test set)
    HIGH_PRIORITY_THRESHOLD = float(os.environ.get("HIGH_PRIORITY_THRESHOLD", "0.65"))
    MEDIUM_PRIORITY_THRESHOLD = float(os.environ.get("MEDIUM_PRIORITY_THRESHOLD", "0.35"))

    # CSRF
    WTF_CSRF_ENABLED = True
    WTF_CSRF_TIME_LIMIT = 3600


class TestingConfig(Config):
    """Configuration for automated test suite."""

    TESTING = True
    WTF_CSRF_ENABLED = False
    SQLALCHEMY_DATABASE_URI = "sqlite:///:memory:"
