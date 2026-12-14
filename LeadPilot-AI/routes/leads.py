"""Lead management, AI scoring, smart follow-up, and CSV batch prediction routes."""
from __future__ import annotations

import io
import json
from pathlib import Path
from typing import Any, Dict

import pandas as pd
from flask import (
    Blueprint,
    current_app,
    flash,
    jsonify,
    redirect,
    render_template,
    request,
    send_file,
    url_for,
)
from flask_login import current_user, login_required
from werkzeug.utils import secure_filename

from database import Campaign, Lead, Prediction, db
from ml.nlp_assistant import generate_followup_recommendations
from ml.predict import predict_batch_leads, predict_single_lead
from ml.preprocessing import (
    CATEGORICAL_CHOICES,
    RAW_FEATURE_COLUMNS,
    validate_batch_dataframe,
    validate_lead_payload,
)

leads_bp = Blueprint("leads", __name__)

DEFAULT_LEAD_VALUES: Dict[str, Any] = {
    "lead_name": "",
    "lead_email": "",
    "notes": "",
    "age": 38,
    "job": "management",
    "marital": "married",
    "education": "tertiary",
    "default": "no",
    "balance": 1250,
    "housing": "no",
    "loan": "no",
    "contact": "cellular",
    "day": 15,
    "month": "may",
    "campaign": 1,
    "pdays": -1,
    "previous": 0,
    "poutcome": "unknown",
}


def _score_and_store_prediction(lead: Lead) -> Dict[str, Any]:
    """Run ML inference on a Lead model instance and persist Prediction record."""
    result = predict_single_lead(lead.to_feature_dict())
    seg = result.get("segment") or {}
    pred = Prediction(
        lead_id=lead.id,
        predicted_class=result["predicted_class"],
        positive_probability=result["positive_probability"],
        priority=result["priority"],
        cluster_id=seg.get("cluster_id"),
        segment_label=seg.get("label"),
        insights_json=json.dumps(result.get("insights", [])),
        model_version=result["model_version"],
    )
    db.session.add(pred)
    db.session.commit()
    return result


@leads_bp.route("/leads")
@login_required
def list_leads():
    search_q = (request.args.get("q") or "").strip()
    priority_filter = (request.args.get("priority") or "").strip()
    job_filter = (request.args.get("job") or "").strip()

    query = Lead.query.filter_by(user_id=current_user.id)
    if search_q:
        like_pat = f"%{search_q}%"
        query = query.filter(
            (Lead.lead_name.ilike(like_pat))
            | (Lead.lead_email.ilike(like_pat))
            | (Lead.job.ilike(like_pat))
        )
    if job_filter:
        query = query.filter(Lead.job == job_filter)

    leads = query.order_by(Lead.updated_at.desc()).all()

    if priority_filter in {"High", "Medium", "Low"}:
        leads = [
            ld
            for ld in leads
            if ld.latest_prediction and ld.latest_prediction.priority == priority_filter
        ]

    return render_template(
        "leads.html",
        leads=leads,
        search_q=search_q,
        priority_filter=priority_filter,
        job_filter=job_filter,
        choices=CATEGORICAL_CHOICES,
    )


@leads_bp.route("/leads/add", methods=["GET", "POST"])
@login_required
def add_lead():
    campaigns = Campaign.query.filter_by(user_id=current_user.id).order_by(Campaign.created_at.desc()).all()

    if request.method == "POST":
        lead_name = (request.form.get("lead_name") or "").strip()
        lead_email = (request.form.get("lead_email") or "").strip()
        notes = (request.form.get("notes") or "").strip()
        campaign_id_raw = (request.form.get("campaign_id") or "").strip()

        cleaned, errors = validate_lead_payload(request.form.to_dict())
        if not lead_name:
            errors.insert(0, "Lead Name is required.")

        if errors:
            for err in errors:
                flash(err, "danger")
            return (
                render_template(
                    "add_lead.html",
                    mode="add",
                    lead_data={**DEFAULT_LEAD_VALUES, **request.form.to_dict()},
                    choices=CATEGORICAL_CHOICES,
                    campaigns=campaigns,
                ),
                400,
            )

        campaign_id = int(campaign_id_raw) if campaign_id_raw.isdigit() else None
        if campaign_id is not None:
            owned = Campaign.query.filter_by(id=campaign_id, user_id=current_user.id).first()
            if not owned:
                campaign_id = None

        lead = Lead(
            user_id=current_user.id,
            campaign_id=campaign_id,
            lead_name=lead_name,
            lead_email=lead_email or None,
            notes=notes or None,
            **cleaned,
        )
        db.session.add(lead)
        db.session.commit()

        try:
            result = _score_and_store_prediction(lead)
            flash(
                f"Lead '{lead.lead_name}' saved and scored: {result['priority']} Priority "
                f"({result['positive_probability_pct']}%).",
                "success",
            )
        except FileNotFoundError as exc:
            flash(f"Lead saved, but ML scoring failed: {exc}", "warning")

        return redirect(url_for("leads.lead_detail", lead_id=lead.id))

    return render_template(
        "add_lead.html",
        mode="add",
        lead_data=DEFAULT_LEAD_VALUES,
        choices=CATEGORICAL_CHOICES,
        campaigns=campaigns,
    )


@leads_bp.route("/leads/<int:lead_id>")
@login_required
def lead_detail(lead_id: int):
    lead = Lead.query.filter_by(id=lead_id, user_id=current_user.id).first_or_404()
    latest = lead.latest_prediction
    insights = []
    if latest and latest.insights_json:
        try:
            insights = json.loads(latest.insights_json)
        except json.JSONDecodeError:
            insights = []

    followup = None
    if latest:
        seg_info = {"cluster_id": latest.cluster_id, "label": latest.segment_label} if latest.segment_label else None
        followup = generate_followup_recommendations(
            lead.to_feature_dict(),
            latest.positive_probability,
            latest.priority,
            seg_info,
        )

    return render_template(
        "lead_detail.html",
        lead=lead,
        latest=latest,
        insights=insights,
        followup=followup,
    )


@leads_bp.route("/leads/<int:lead_id>/edit", methods=["GET", "POST"])
@login_required
def edit_lead(lead_id: int):
    lead = Lead.query.filter_by(id=lead_id, user_id=current_user.id).first_or_404()
    campaigns = Campaign.query.filter_by(user_id=current_user.id).order_by(Campaign.created_at.desc()).all()

    if request.method == "POST":
        lead_name = (request.form.get("lead_name") or "").strip()
        lead_email = (request.form.get("lead_email") or "").strip()
        notes = (request.form.get("notes") or "").strip()
        campaign_id_raw = (request.form.get("campaign_id") or "").strip()

        cleaned, errors = validate_lead_payload(request.form.to_dict())
        if not lead_name:
            errors.insert(0, "Lead Name is required.")

        if errors:
            for err in errors:
                flash(err, "danger")
            return (
                render_template(
                    "add_lead.html",
                    mode="edit",
                    lead=lead,
                    lead_data={**lead.to_feature_dict(), **request.form.to_dict()},
                    choices=CATEGORICAL_CHOICES,
                    campaigns=campaigns,
                ),
                400,
            )

        lead.lead_name = lead_name
        lead.lead_email = lead_email or None
        lead.notes = notes or None
        if campaign_id_raw.isdigit():
            owned = Campaign.query.filter_by(id=int(campaign_id_raw), user_id=current_user.id).first()
            lead.campaign_id = owned.id if owned else None
        else:
            lead.campaign_id = None

        for key, val in cleaned.items():
            setattr(lead, key, val)

        db.session.commit()
        try:
            result = _score_and_store_prediction(lead)
            flash(
                f"Lead updated & re-scored: {result['priority']} Priority ({result['positive_probability_pct']}%).",
                "success",
            )
        except FileNotFoundError as exc:
            flash(f"Lead updated, but ML scoring failed: {exc}", "warning")

        return redirect(url_for("leads.lead_detail", lead_id=lead.id))

    lead_data = {
        "lead_name": lead.lead_name,
        "lead_email": lead.lead_email or "",
        "notes": lead.notes or "",
        "campaign_id": lead.campaign_id or "",
        **lead.to_feature_dict(),
    }
    return render_template(
        "add_lead.html",
        mode="edit",
        lead=lead,
        lead_data=lead_data,
        choices=CATEGORICAL_CHOICES,
        campaigns=campaigns,
    )


@leads_bp.route("/leads/<int:lead_id>/delete", methods=["POST"])
@login_required
def delete_lead(lead_id: int):
    lead = Lead.query.filter_by(id=lead_id, user_id=current_user.id).first_or_404()
    name = lead.lead_name
    db.session.delete(lead)
    db.session.commit()
    flash(f"Lead '{name}' and its prediction history were deleted.", "info")
    return redirect(url_for("leads.list_leads"))


@leads_bp.route("/leads/<int:lead_id>/score", methods=["POST"])
@login_required
def rescore_lead(lead_id: int):
    lead = Lead.query.filter_by(id=lead_id, user_id=current_user.id).first_or_404()
    try:
        result = _score_and_store_prediction(lead)
        flash(
            f"New prediction recorded: {result['priority']} Priority ({result['positive_probability_pct']}%).",
            "success",
        )
    except FileNotFoundError as exc:
        flash(str(exc), "danger")
    return redirect(url_for("leads.lead_detail", lead_id=lead.id))


@leads_bp.route("/leads/<int:lead_id>/outcome", methods=["POST"])
@login_required
def update_outcome(lead_id: int):
    lead = Lead.query.filter_by(id=lead_id, user_id=current_user.id).first_or_404()
    outcome = (request.form.get("actual_outcome") or "").strip().lower()
    if outcome in {"yes", "no"}:
        lead.actual_outcome = outcome
        flash(f"Verified actual outcome recorded as '{outcome}'.", "success")
    else:
        lead.actual_outcome = None
        flash("Verified outcome cleared.", "info")
    db.session.commit()
    return redirect(url_for("leads.lead_detail", lead_id=lead.id))


@leads_bp.route("/leads/import-sample", methods=["POST"])
@login_required
def import_sample_leads():
    """Import 10 anonymized sample records from data/bank.csv (stripping duration & y) for live demo."""
    sample_csv = Path(current_app.root_path) / "data" / "bank.csv"
    if not sample_csv.exists():
        flash("Sample dataset file data/bank.csv is unavailable.", "warning")
        return redirect(url_for("leads.list_leads"))

    df = pd.read_csv(sample_csv, sep=";")
    # Take a balanced sample (5 positive-pattern, 5 general) while stripping duration & y before scoring
    sample_df = df.sample(n=min(10, len(df)), random_state=42)[RAW_FEATURE_COLUMNS].reset_index(drop=True)

    created = 0
    for idx, row in sample_df.iterrows():
        payload = {col: row[col] for col in RAW_FEATURE_COLUMNS}
        cleaned, errors = validate_lead_payload(payload)
        if errors:
            continue
        lead = Lead(
            user_id=current_user.id,
            lead_name=f"UCI Sample Lead #{idx + 1}",
            notes="Imported from UCI bank.csv (pre-call features only; duration & target excluded).",
            **cleaned,
        )
        db.session.add(lead)
        db.session.flush()
        _score_and_store_prediction(lead)
        created += 1

    db.session.commit()
    flash(f"Imported and scored {created} sample pre-call leads using the trained ML pipelines.", "success")
    return redirect(url_for("leads.list_leads"))


@leads_bp.route("/predict", methods=["GET", "POST"])
@login_required
def predict_page():
    prediction_result = None
    form_data = dict(DEFAULT_LEAD_VALUES)
    saved_lead_id = None

    if request.method == "POST":
        form_data = {**DEFAULT_LEAD_VALUES, **request.form.to_dict()}
        cleaned, errors = validate_lead_payload(form_data)
        save_to_db = request.form.get("save_lead") == "1"
        lead_name = (request.form.get("lead_name") or "").strip()

        if save_to_db and not lead_name:
            errors.insert(0, "Please enter a Lead Name to save the prediction to the database.")

        if errors:
            for err in errors:
                flash(err, "danger")
            return (
                render_template(
                    "predict.html",
                    lead_data=form_data,
                    choices=CATEGORICAL_CHOICES,
                    result=None,
                    saved_lead_id=None,
                ),
                400,
            )

        try:
            prediction_result = predict_single_lead(cleaned)
        except FileNotFoundError as exc:
            flash(str(exc), "danger")
            return (
                render_template(
                    "predict.html",
                    lead_data=form_data,
                    choices=CATEGORICAL_CHOICES,
                    result=None,
                    saved_lead_id=None,
                ),
                503,
            )

        if save_to_db:
            lead = Lead(
                user_id=current_user.id,
                lead_name=lead_name,
                lead_email=(request.form.get("lead_email") or "").strip() or None,
                **cleaned,
            )
            db.session.add(lead)
            db.session.flush()
            seg = prediction_result.get("segment") or {}
            pred = Prediction(
                lead_id=lead.id,
                predicted_class=prediction_result["predicted_class"],
                positive_probability=prediction_result["positive_probability"],
                priority=prediction_result["priority"],
                cluster_id=seg.get("cluster_id"),
                segment_label=seg.get("label"),
                insights_json=json.dumps(prediction_result.get("insights", [])),
                model_version=prediction_result["model_version"],
            )
            db.session.add(pred)
            db.session.commit()
            saved_lead_id = lead.id
            flash(f"Prediction completed and saved under '{lead.lead_name}'.", "success")

    return render_template(
        "predict.html",
        lead_data=form_data,
        choices=CATEGORICAL_CHOICES,
        result=prediction_result,
        saved_lead_id=saved_lead_id,
    )


@leads_bp.route("/batch-predict", methods=["GET", "POST"])
@login_required
def batch_predict():
    batch_results = None
    batch_summary = None
    has_download = False

    if request.method == "POST":
        file = request.files.get("csv_file")
        if not file or not file.filename:
            flash("Please choose a CSV file to upload.", "danger")
            return render_template("batch_predict.html", results=None, summary=None, has_download=False), 400

        filename = secure_filename(file.filename)
        if not filename.lower().endswith(".csv"):
            flash("Only .csv files are permitted.", "danger")
            return render_template("batch_predict.html", results=None, summary=None, has_download=False), 400

        try:
            raw_bytes = file.read()
            if not raw_bytes:
                flash("Uploaded CSV file is empty.", "danger")
                return render_template("batch_predict.html", results=None, summary=None, has_download=False), 400

            text_stream = io.StringIO(raw_bytes.decode("utf-8-sig"))
            first_line = text_stream.readline()
            text_stream.seek(0)
            sep = ";" if first_line.count(";") > first_line.count(",") else ","
            df = pd.read_csv(text_stream, sep=sep)
        except Exception:
            flash("Could not parse CSV file. Ensure valid UTF-8 comma or semicolon delimited format.", "danger")
            return render_template("batch_predict.html", results=None, summary=None, has_download=False), 400

        if len(df) > 2000:
            flash("Batch limit exceeded: please upload at most 2,000 rows per file.", "danger")
            return render_template("batch_predict.html", results=None, summary=None, has_download=False), 400

        safe_df, errors = validate_batch_dataframe(df)
        if errors:
            for err in errors:
                flash(err, "danger")
            return render_template("batch_predict.html", results=None, summary=None, has_download=False), 400

        try:
            scored_df = predict_batch_leads(safe_df)
        except FileNotFoundError as exc:
            flash(str(exc), "danger")
            return render_template("batch_predict.html", results=None, summary=None, has_download=False), 503

        upload_dir = Path(current_app.config["UPLOAD_FOLDER"])
        upload_dir.mkdir(parents=True, exist_ok=True)
        out_file = upload_dir / f"user_{current_user.id}_batch_results.csv"
        scored_df.to_csv(out_file, index=False)

        priority_counts = scored_df["priority"].value_counts().to_dict()
        batch_summary = {
            "total": int(len(scored_df)),
            "high": int(priority_counts.get("High", 0)),
            "medium": int(priority_counts.get("Medium", 0)),
            "low": int(priority_counts.get("Low", 0)),
            "avg_prob_pct": round(float(scored_df["positive_probability_pct"].mean()), 2),
        }
        batch_results = scored_df.head(50).to_dict(orient="records")
        has_download = True
        flash(f"Successfully scored {batch_summary['total']} leads in batch.", "success")

    return render_template(
        "batch_predict.html",
        results=batch_results,
        summary=batch_summary,
        has_download=has_download,
        required_cols=RAW_FEATURE_COLUMNS,
    )


@leads_bp.route("/batch-predict/download")
@login_required
def download_batch_results():
    out_file = Path(current_app.config["UPLOAD_FOLDER"]) / f"user_{current_user.id}_batch_results.csv"
    if not out_file.exists():
        flash("No batch prediction results found to download. Please run a batch upload first.", "warning")
        return redirect(url_for("leads.batch_predict"))
    return send_file(
        out_file,
        mimetype="text/csv",
        as_attachment=True,
        download_name="leadpilot_batch_predictions.csv",
    )


@leads_bp.route("/api/predict", methods=["POST"])
@login_required
def api_predict():
    payload = request.get_json(silent=True)
    if not isinstance(payload, dict):
        return jsonify({"error": "Invalid JSON body."}), 400

    cleaned, errors = validate_lead_payload(payload)
    if errors:
        return jsonify({"error": "Validation failed", "details": errors}), 400

    try:
        result = predict_single_lead(cleaned)
    except FileNotFoundError as exc:
        return jsonify({"error": str(exc)}), 503

    return jsonify(result), 200
