"""Dashboard, analytics, customer segmentation, and marketing assistant routes."""
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Any, Dict

from flask import Blueprint, current_app, flash, jsonify, redirect, render_template, request, url_for
from flask_login import current_user, login_required

from database import Campaign, Lead, Prediction, db
from ml.nlp_assistant import generate_marketing_content

main_bp = Blueprint("main", __name__)


def _load_json_safe(path_str: str) -> Dict[str, Any]:
    path = Path(path_str)
    if not path.exists():
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}


def _compute_user_dashboard_metrics(user_id: int) -> Dict[str, Any]:
    """Calculate live KPIs and chart series strictly from SQLite records for the active user."""
    leads = Lead.query.filter_by(user_id=user_id).order_by(Lead.updated_at.desc()).all()
    total_leads = len(leads)

    priority_counts = {"High": 0, "Medium": 0, "Low": 0, "Unscored": 0}
    segment_counter: Counter[str] = Counter()
    probs = []

    verified_leads = [ld for ld in leads if ld.actual_outcome in {"yes", "no"}]
    actual_positives = sum(1 for ld in verified_leads if ld.actual_outcome == "yes")
    verified_count = len(verified_leads)
    conversion_rate_pct = round(100.0 * actual_positives / verified_count, 2) if verified_count > 0 else None

    for ld in leads:
        latest = ld.latest_prediction
        if latest:
            priority_counts[latest.priority] = priority_counts.get(latest.priority, 0) + 1
            probs.append(latest.positive_probability)
            seg_name = latest.segment_label or "Unassigned"
            segment_counter[seg_name] += 1
        else:
            priority_counts["Unscored"] += 1

    recent_predictions = (
        db.session.query(Prediction, Lead)
        .join(Lead, Prediction.lead_id == Lead.id)
        .filter(Lead.user_id == user_id)
        .order_by(Prediction.predicted_at.desc())
        .limit(8)
        .all()
    )

    avg_probability_pct = round(100.0 * sum(probs) / len(probs), 2) if probs else 0.0

    return {
        "total_leads": total_leads,
        "high_priority": priority_counts["High"],
        "medium_priority": priority_counts["Medium"],
        "low_priority": priority_counts["Low"],
        "unscored": priority_counts["Unscored"],
        "verified_count": verified_count,
        "actual_positives": actual_positives,
        "conversion_rate_pct": conversion_rate_pct,
        "avg_probability_pct": avg_probability_pct,
        "segment_distribution": [
            {"label": label, "count": count} for label, count in segment_counter.most_common()
        ],
        "recent_predictions": [
            {
                "lead_id": ld.id,
                "lead_name": ld.lead_name,
                "job": ld.job,
                "probability_pct": round(pred.positive_probability * 100.0, 2),
                "priority": pred.priority,
                "segment_label": pred.segment_label or "N/A",
                "predicted_at": pred.predicted_at.strftime("%Y-%m-%d %H:%M"),
            }
            for pred, ld in recent_predictions
        ],
    }


@main_bp.route("/")
def index():
    if current_user.is_authenticated:
        return redirect(url_for("main.dashboard"))
    return redirect(url_for("auth.login"))


@main_bp.route("/dashboard")
@login_required
def dashboard():
    stats = _compute_user_dashboard_metrics(current_user.id)
    model_meta = _load_json_safe(current_app.config["MODEL_METADATA_PATH"])
    seg_meta = _load_json_safe(current_app.config["SEGMENTATION_METADATA_PATH"])
    return render_template(
        "dashboard.html",
        stats=stats,
        model_meta=model_meta,
        seg_meta=seg_meta,
    )


@main_bp.route("/analytics")
@login_required
def analytics():
    model_meta = _load_json_safe(current_app.config["MODEL_METADATA_PATH"])
    user_stats = _compute_user_dashboard_metrics(current_user.id)
    return render_template("analytics.html", model_meta=model_meta, user_stats=user_stats)


@main_bp.route("/segmentation")
@login_required
def segmentation():
    seg_meta = _load_json_safe(current_app.config["SEGMENTATION_METADATA_PATH"])
    user_stats = _compute_user_dashboard_metrics(current_user.id)
    return render_template("segmentation.html", seg_meta=seg_meta, user_stats=user_stats)


@main_bp.route("/marketing", methods=["GET", "POST"])
@login_required
def marketing():
    generated = None
    form_values = {
        "purpose": "Term Deposit Re-Engagement",
        "target_audience": "Warm Re-Engagement Prospects",
        "product_service": "Flexible Fixed-Return Term Deposit",
        "tone": "professional",
    }

    if request.method == "POST":
        action = request.form.get("action", "generate")
        if action == "create_campaign":
            name = (request.form.get("campaign_name") or "").strip()
            ctype = (request.form.get("campaign_type") or "Direct Outreach").strip()
            audience = (request.form.get("campaign_audience") or "").strip()
            if not name:
                flash("Campaign name is required.", "danger")
            else:
                camp = Campaign(
                    user_id=current_user.id,
                    campaign_name=name,
                    campaign_type=ctype,
                    target_audience=audience or None,
                )
                db.session.add(camp)
                db.session.commit()
                flash(f"Campaign '{name}' created.", "success")
                return redirect(url_for("main.marketing"))
        else:
            form_values = {
                "purpose": (request.form.get("purpose") or "").strip(),
                "target_audience": (request.form.get("target_audience") or "").strip(),
                "product_service": (request.form.get("product_service") or "").strip(),
                "tone": (request.form.get("tone") or "professional").strip(),
            }
            if not form_values["purpose"] or not form_values["product_service"]:
                flash("Please provide both Campaign Purpose and Product/Service.", "danger")
            else:
                generated = generate_marketing_content(**form_values)

    campaigns = Campaign.query.filter_by(user_id=current_user.id).order_by(Campaign.created_at.desc()).all()
    seg_meta = _load_json_safe(current_app.config["SEGMENTATION_METADATA_PATH"])
    return render_template(
        "marketing.html",
        generated=generated,
        form_values=form_values,
        campaigns=campaigns,
        clusters=seg_meta.get("clusters", []),
    )


@main_bp.route("/api/dashboard-stats")
@login_required
def api_dashboard_stats():
    return jsonify(_compute_user_dashboard_metrics(current_user.id)), 200


@main_bp.route("/api/marketing/generate", methods=["POST"])
@login_required
def api_marketing_generate():
    payload = request.get_json(silent=True)
    if not isinstance(payload, dict):
        return jsonify({"error": "Invalid JSON body."}), 400
    purpose = (payload.get("purpose") or "").strip()
    product = (payload.get("product_service") or "").strip()
    if not purpose or not product:
        return jsonify({"error": "Both 'purpose' and 'product_service' are required."}), 400

    res = generate_marketing_content(
        purpose=purpose,
        target_audience=(payload.get("target_audience") or "Target Prospects").strip(),
        product_service=product,
        tone=(payload.get("tone") or "professional").strip(),
    )
    return jsonify(res), 200
