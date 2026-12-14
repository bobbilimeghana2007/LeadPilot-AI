"""Automated tests for SQLAlchemy models and relationships."""
from __future__ import annotations

from app import create_app
from config import TestingConfig
from database import Campaign, Lead, Prediction, User, db


def test_user_password_hashing_and_relationships():
    app = create_app(TestingConfig)
    with app.app_context():
        db.create_all()

        user = User(username="alice", email="alice@example.com", full_name="Alice Tester")
        user.set_password("StrongPass123!")
        assert user.password_hash != "StrongPass123!"
        assert user.check_password("StrongPass123!") is True
        assert user.check_password("wrong") is False

        db.session.add(user)
        db.session.commit()

        camp = Campaign(user_id=user.id, campaign_name="Q1 Promo", campaign_type="Email")
        db.session.add(camp)
        db.session.commit()

        lead = Lead(
            user_id=user.id,
            campaign_id=camp.id,
            lead_name="Bob Prospect",
            age=40,
            job="management",
            marital="married",
            education="tertiary",
            default="no",
            balance=2000,
            housing="no",
            loan="no",
            contact="cellular",
            day=15,
            month="may",
            campaign=1,
            pdays=-1,
            previous=0,
            poutcome="unknown",
        )
        db.session.add(lead)
        db.session.flush()

        pred = Prediction(
            lead_id=lead.id,
            predicted_class=1,
            positive_probability=0.72,
            priority="High",
            cluster_id=3,
            segment_label="Warm Re-Engagement Prospects",
            model_version="rf-bank-v1.0",
        )
        db.session.add(pred)
        db.session.commit()

        assert lead.latest_prediction.priority == "High"
        assert user.leads[0].lead_name == "Bob Prospect"

        # Cascade delete removes predictions when lead is deleted
        db.session.delete(lead)
        db.session.commit()
        assert Prediction.query.count() == 0
