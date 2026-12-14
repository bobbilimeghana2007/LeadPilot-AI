"""SQLAlchemy database models and helper utilities for LeadPilot AI."""
from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Dict

from flask_login import UserMixin
from flask_sqlalchemy import SQLAlchemy
from werkzeug.security import check_password_hash, generate_password_hash

db = SQLAlchemy()


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


class User(UserMixin, db.Model):
    """Registered platform user with hashed credentials."""

    __tablename__ = "users"

    id = db.Column(db.Integer, primary_key=True)
    username = db.Column(db.String(80), unique=True, nullable=False, index=True)
    email = db.Column(db.String(120), unique=True, nullable=False, index=True)
    full_name = db.Column(db.String(120), nullable=True)
    company_name = db.Column(db.String(120), nullable=True)
    password_hash = db.Column(db.String(256), nullable=False)
    created_at = db.Column(db.DateTime(timezone=True), default=_utcnow, nullable=False)

    leads = db.relationship("Lead", backref="owner", lazy=True, cascade="all, delete-orphan")
    campaigns = db.relationship("Campaign", backref="owner", lazy=True, cascade="all, delete-orphan")

    def set_password(self, password: str) -> None:
        self.password_hash = generate_password_hash(password)

    def check_password(self, password: str) -> bool:
        return check_password_hash(self.password_hash, password)

    def __repr__(self) -> str:
        return f"<User {self.username}>"


class Lead(db.Model):
    """Customer lead record matching UCI Bank Marketing pre-call input schema."""

    __tablename__ = "leads"

    id = db.Column(db.Integer, primary_key=True)
    user_id = db.Column(db.Integer, db.ForeignKey("users.id", ondelete="CASCADE"), nullable=False, index=True)
    campaign_id = db.Column(db.Integer, db.ForeignKey("campaigns.id", ondelete="SET NULL"), nullable=True)

    lead_name = db.Column(db.String(120), nullable=False)
    lead_email = db.Column(db.String(120), nullable=True)
    notes = db.Column(db.Text, nullable=True)

    # 15 pre-call model features (no duration)
    age = db.Column(db.Integer, nullable=False)
    job = db.Column(db.String(40), nullable=False)
    marital = db.Column(db.String(20), nullable=False)
    education = db.Column(db.String(20), nullable=False)
    default = db.Column(db.String(10), nullable=False, default="no")
    balance = db.Column(db.Integer, nullable=False, default=0)
    housing = db.Column(db.String(10), nullable=False, default="no")
    loan = db.Column(db.String(10), nullable=False, default="no")
    contact = db.Column(db.String(20), nullable=False, default="cellular")
    day = db.Column(db.Integer, nullable=False, default=15)
    month = db.Column(db.String(10), nullable=False, default="may")
    campaign = db.Column(db.Integer, nullable=False, default=1)
    pdays = db.Column(db.Integer, nullable=False, default=-1)
    previous = db.Column(db.Integer, nullable=False, default=0)
    poutcome = db.Column(db.String(20), nullable=False, default="unknown")

    # Optional verified real-world outcome once known ('yes', 'no', or None)
    actual_outcome = db.Column(db.String(10), nullable=True)

    created_at = db.Column(db.DateTime(timezone=True), default=_utcnow, nullable=False)
    updated_at = db.Column(db.DateTime(timezone=True), default=_utcnow, onupdate=_utcnow, nullable=False)

    predictions = db.relationship(
        "Prediction",
        backref="lead",
        lazy=True,
        order_by="Prediction.predicted_at.desc()",
        cascade="all, delete-orphan",
    )

    @property
    def latest_prediction(self) -> "Prediction | None":
        return self.predictions[0] if self.predictions else None

    def to_feature_dict(self) -> Dict[str, Any]:
        """Return exact 15 pre-call features expected by ML pipeline."""
        return {
            "age": self.age,
            "job": self.job,
            "marital": self.marital,
            "education": self.education,
            "default": self.default,
            "balance": self.balance,
            "housing": self.housing,
            "loan": self.loan,
            "contact": self.contact,
            "day": self.day,
            "month": self.month,
            "campaign": self.campaign,
            "pdays": self.pdays,
            "previous": self.previous,
            "poutcome": self.poutcome,
        }

    def __repr__(self) -> str:
        return f"<Lead {self.id}: {self.lead_name}>"


class Prediction(db.Model):
    """Stored ML scoring output and assigned customer segment for a lead."""

    __tablename__ = "predictions"

    id = db.Column(db.Integer, primary_key=True)
    lead_id = db.Column(db.Integer, db.ForeignKey("leads.id", ondelete="CASCADE"), nullable=False, index=True)
    predicted_class = db.Column(db.Integer, nullable=False)  # 0 or 1
    positive_probability = db.Column(db.Float, nullable=False)
    priority = db.Column(db.String(20), nullable=False, index=True)  # High, Medium, Low
    cluster_id = db.Column(db.Integer, nullable=True)
    segment_label = db.Column(db.String(120), nullable=True)
    insights_json = db.Column(db.Text, nullable=True)
    model_version = db.Column(db.String(40), nullable=False)
    predicted_at = db.Column(db.DateTime(timezone=True), default=_utcnow, nullable=False, index=True)

    def __repr__(self) -> str:
        return f"<Prediction lead={self.lead_id} prob={self.positive_probability:.3f} priority={self.priority}>"


class Campaign(db.Model):
    """Marketing campaign record owned by a user."""

    __tablename__ = "campaigns"

    id = db.Column(db.Integer, primary_key=True)
    user_id = db.Column(db.Integer, db.ForeignKey("users.id", ondelete="CASCADE"), nullable=False, index=True)
    campaign_name = db.Column(db.String(120), nullable=False)
    campaign_type = db.Column(db.String(60), nullable=False, default="Direct Outreach")
    target_audience = db.Column(db.String(120), nullable=True)
    created_at = db.Column(db.DateTime(timezone=True), default=_utcnow, nullable=False)

    leads = db.relationship("Lead", backref="campaign_ref", lazy=True)

    def __repr__(self) -> str:
        return f"<Campaign {self.campaign_name}>"
