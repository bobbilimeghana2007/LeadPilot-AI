"""Generate SVC BUILDATHON 2026 DOCX documentation from actual model metadata and plots."""
from __future__ import annotations

import json
from pathlib import Path

from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.shared import Inches, Pt, RGBColor

BASE_DIR = Path(__file__).resolve().parent.parent
MODELS_DIR = BASE_DIR / "models"
PLOTS_DIR = BASE_DIR / "static" / "images" / "ml"
SCREENSHOTS_DIR = BASE_DIR / "screenshots"
OUT_DOCX = BASE_DIR / "docs" / "project_documentation.docx"


def _add_heading(doc: Document, text: str, level: int = 1) -> None:
    h = doc.add_heading(text, level=level)
    for run in h.runs:
        run.font.color.rgb = RGBColor(15, 23, 42)


def _add_table(doc: Document, headers: list[str], rows: list[list[str]]) -> None:
    table = doc.add_table(rows=1, cols=len(headers))
    table.style = "Light Grid Accent 1"
    hdr_cells = table.rows[0].cells
    for idx, h in enumerate(headers):
        hdr_cells[idx].text = h
    for row in rows:
        row_cells = table.add_row().cells
        for idx, val in enumerate(row):
            row_cells[idx].text = str(val)
    doc.add_paragraph("")


def build_documentation() -> Path:
    model_meta = json.loads((MODELS_DIR / "model_metadata.json").read_text(encoding="utf-8"))
    seg_meta = json.loads((MODELS_DIR / "segmentation_metadata.json").read_text(encoding="utf-8"))

    ds = model_meta["dataset_stats"]
    cv = model_meta["cv_validation"]
    tm = model_meta["test_metrics"]
    cm = tm["confusion_matrix"]

    doc = Document()
    style = doc.styles["Normal"]
    style.font.name = "Calibri"
    style.font.size = Pt(11)

    # Cover Block
    title = doc.add_paragraph()
    title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = title.add_run("LEADPILOT AI\n")
    r.bold = True
    r.font.size = Pt(26)
    r.font.color.rgb = RGBColor(2, 132, 199)

    sub = title.add_run("Intelligent Lead Scoring & Business Growth Automation Platform\n")
    sub.bold = True
    sub.font.size = Pt(14)

    meta_p = doc.add_paragraph()
    meta_p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    meta_p.add_run(
        "SVC BUILDATHON 2026 | Problem Statement 02: AI-Powered Business Growth & Marketing Automation Platform\n"
        f"Model Version: {model_meta['model_version']} | Dataset: UCI Bank Marketing ({ds['rows']:,} records)"
    )
    doc.add_page_break()

    # 1. Abstract
    _add_heading(doc, "1. Abstract", 1)
    doc.add_paragraph(
        "Businesses running direct marketing campaigns receive thousands of customer enquiries yet often rely on "
        "manual or unprioritized outreach, wasting advisor effort on low-propensity contacts while missing high-intent leads. "
        "LeadPilot AI is a full-stack Python/Flask and Scikit-learn web platform engineered to predict pre-call positive "
        "campaign response probability, prioritize leads into actionable tiers, discover unsupervised customer segments, "
        "and provide data-grounded follow-up and marketing template recommendations. Trained on the UCI Machine Learning "
        "Repository Bank Marketing dataset (45,211 records) with strict leakage prevention (excluding post-call duration), "
        f"the Random Forest pipeline achieves a held-out ROC-AUC of {tm['roc_auc']} and lifts High-priority tier conversion "
        f"to {tm['tier_calibration'][0]['actual_conversion_rate_pct']}% compared to the {ds['target_positive_rate_pct']}% base rate."
    )

    # 2. Project Overview
    _add_heading(doc, "2. Project Overview", 1)
    doc.add_paragraph(
        "LeadPilot AI combines supervised classification (RandomForestClassifier), unsupervised clustering (KMeans), "
        "and local TF-IDF cosine-similarity matching inside a multi-user Flask web workspace backed by SQLite. "
        "It demonstrates end-to-end campaign lead-scoring methodology using term-deposit subscription as a proxy for "
        "positive marketing conversion."
    )

    # 3. Problem Statement
    _add_heading(doc, "3. Problem Statement", 1)
    doc.add_paragraph(
        "Problem Statement 02 (SVC BUILDATHON 2026): Businesses struggle to identify which prospective customers are most "
        "likely to respond positively to marketing campaigns, leading to inefficient outreach allocation, contact fatigue, "
        "and inconsistent follow-up messaging."
    )

    # 4. Objectives
    _add_heading(doc, "4. Objectives", 1)
    for obj in [
        "Analyze customer demographic, financial, and campaign history features without post-call data leakage.",
        "Predict positive campaign response probability using a reproducible Scikit-learn Random Forest pipeline.",
        "Prioritize leads into High, Medium, and Low tiers based on cross-validated probability thresholds.",
        "Discover distinct customer segments via K-Means clustering and silhouette analysis.",
        "Provide transparent follow-up recommendations and TF-IDF-assisted marketing templates.",
        "Deliver an authenticated, ownership-isolated Flask web application with live SQLite analytics and CSV batch scoring.",
    ]:
        doc.add_paragraph(obj, style="List Bullet")

    # 5. Proposed Solution
    _add_heading(doc, "5. Proposed Solution", 1)
    doc.add_paragraph(
        "LeadPilot AI integrates a leakage-safe ML inference engine with a responsive dark-navy SaaS dashboard. "
        "Sales or marketing teams can score individual prospects, manage leads in SQLite, upload CSV batches, inspect "
        "permutation feature importance, explore K-Means segments, and generate structured campaign copy."
    )

    # 6. System Architecture
    _add_heading(doc, "6. System Architecture", 1)
    doc.add_paragraph(
        "The application uses a modular Flask blueprint architecture separating configuration (config.py), "
        "ORM models (database/db.py), ML preprocessing/training/inference (ml/), route controllers (routes/auth.py, "
        "routes/leads.py, routes/main.py), Jinja2 templates, and static assets (Chart.js, CSS3, JS)."
    )

    # 7. Technology Stack
    _add_heading(doc, "7. Technology Stack", 1)
    _add_table(
        doc,
        ["Layer", "Technologies Used"],
        [
            ["Backend & Security", "Python 3.14, Flask 3.0.3, Flask-Login, Flask-SQLAlchemy, Flask-WTF (CSRF), Werkzeug"],
            ["Database", "SQLite via SQLAlchemy ORM (User, Lead, Prediction, Campaign)"],
            ["Machine Learning", "Scikit-learn 1.8.0 (RandomForestClassifier, KMeans, TF-IDF), Pandas, NumPy, Joblib"],
            ["Visualization & UI", "HTML5, CSS3, JavaScript, Chart.js, Font Awesome, Matplotlib, Seaborn"],
            ["Testing & Docs", "pytest, python-docx"],
        ],
    )

    # 8. Dataset Information
    _add_heading(doc, "8. Dataset Information", 1)
    doc.add_paragraph(
        "Source: UCI Machine Learning Repository — Bank Marketing Dataset (ID 222), "
        "https://archive.ics.uci.edu/dataset/222/bank+marketing. Attribution: S. Moro, R. Laureano, and P. Cortez (2011). "
        "License: Creative Commons Attribution 4.0 International (CC BY 4.0)."
    )
    _add_table(
        doc,
        ["Property", "Observed Value (data/bank-full.csv)"],
        [
            ["Records / Columns", f"{ds['rows']:,} rows x {ds['columns']} columns (semicolon-delimited)"],
            ["Missing Values / Duplicates", f"{ds['missing_values_total']} NaNs / {ds['duplicate_rows']} exact duplicates"],
            ["Target Class Distribution (`y`)", f"no = {ds['target_counts']['no']:,} ({100 - ds['target_positive_rate_pct']:.2f}%), yes = {ds['target_counts']['yes']:,} ({ds['target_positive_rate_pct']:.2f}%)"],
            ["`pdays` Sentinel Discovery", f"{ds['pdays_minus_one_count']:,} records with pdays = -1; {ds['pdays_999_count']} with pdays = 999"],
        ],
    )

    # 9. Data Preprocessing
    _add_heading(doc, "9. Data Preprocessing & Leakage Prevention", 1)
    for item in [
        "Excluded `duration` from all training, inference, and UI forms because call duration is only known post-call.",
        "Excluded target `y` from all feature pipelines and stripped `duration`/`y` automatically during batch CSV scoring.",
        "Engineered `previously_contacted` (binary flag handling both `-1` in bank-full.csv and `999` convention) and `pdays_clean` (0 for uncontacted leads).",
        "Applied stratified 80/20 train/test split (`random_state=42`) prior to fitting `StandardScaler` and `OneHotEncoder` inside a Scikit-learn `ColumnTransformer`.",
    ]:
        doc.add_paragraph(item, style="List Bullet")

    # 10. Random Forest Methodology
    _add_heading(doc, "10. Random Forest Methodology", 1)
    doc.add_paragraph(
        "RandomForestClassifier (250 trees, max_depth=18, min_samples_leaf=4, class_weight='balanced_subsample', "
        "random_state=42) was wrapped in a Scikit-learn Pipeline alongside BankFeatureEngineer and ColumnTransformer. "
        "5-fold Stratified Cross-Validation on the 80% training split (36,168 rows) validated out-of-fold probabilities "
        f"(CV ROC-AUC = {cv['cv_roc_auc']}, CV PR-AUC = {cv['cv_pr_auc']}, optimal F1 threshold = {cv['cv_optimal_f1_threshold']}) "
        "without ever touching the 20% held-out test set. Operational priority tiers are Low (< 0.35), Medium (0.35–0.65), and High (>= 0.65)."
    )

    # 11. K-Means Methodology
    _add_heading(doc, "11. K-Means & TF-IDF Methodology", 1)
    doc.add_paragraph(
        "Customer & campaign features (excluding `duration`, `day`, and `y`) were scaled and one-hot encoded. "
        "Silhouette analysis across k = 2..6 on an 8,000-row sample identified k = 4 as the best multi-segment partition "
        f"(silhouette = {seg_meta['silhouette_score_sample']}). Additionally, a local TF-IDF + cosine-similarity matcher "
        "(Model 3) ranks marketing templates for follow-up and campaign copy generation."
    )

    # 12. Actual Evaluation Results
    _add_heading(doc, "12. Actual Evaluation Results", 1)
    _add_table(
        doc,
        ["Metric (Held-Out Test Set, n=9,043)", "Actual Result"],
        [
            ["Accuracy", str(tm["accuracy"])],
            ["Precision (Positive Class `yes`)", str(tm["precision"])],
            ["Recall (Positive Class `yes`)", str(tm["recall"])],
            ["F1-Score (Positive Class `yes`)", str(tm["f1_score"])],
            ["ROC-AUC", str(tm["roc_auc"])],
            ["PR-AUC (Average Precision)", str(tm["pr_auc"])],
            ["Confusion Matrix (TN / FP / FN / TP)", f"{cm['tn']:,} / {cm['fp']:,} / {cm['fn']:,} / {cm['tp']:,}"],
        ],
    )

    _add_table(
        doc,
        ["Priority Tier", "Test Leads", "Share (%)", "Actual Positives", "Observed Conversion Rate (%)"],
        [
            [t["tier"], f"{t['count']:,}", f"{t['share_pct']}%", f"{t['actual_positives']:,}", f"{t['actual_conversion_rate_pct']}%"]
            for t in tm["tier_calibration"]
        ],
    )

    _add_table(
        doc,
        ["Cluster ID & Data-Derived Label", "Size", "Share (%)", "Mean Age", "Median Balance", "Observed Yes Rate (%)"],
        [
            [f"C{c['cluster_id']}: {c['label']}", f"{c['size']:,}", f"{c['share_pct']}%", str(c["mean_age"]), f"EUR {c['median_balance']:,.0f}", f"{c['observed_yes_rate_pct']}%"]
            for c in seg_meta["clusters"]
        ],
    )

    for img_name, caption in [
        ("confusion_matrix.png", "Figure 1: Held-Out Test Set Confusion Matrix"),
        ("roc_curve.png", "Figure 2: Random Forest ROC Curve"),
        ("feature_importance.png", "Figure 3: Held-Out Permutation Feature Importance"),
        ("cluster_pca.png", "Figure 4: K-Means 2D PCA Cluster Separation"),
    ]:
        img_path = PLOTS_DIR / img_name
        if img_path.exists():
            doc.add_picture(str(img_path), width=Inches(5.6))
            cap_p = doc.add_paragraph(caption)
            cap_p.alignment = WD_ALIGN_PARAGRAPH.CENTER

    # 13. Database Design
    _add_heading(doc, "13. Database Design", 1)
    _add_table(
        doc,
        ["Table", "Key Columns & Relationships"],
        [
            ["users", "id (PK), username, email, full_name, company_name, password_hash, created_at"],
            ["leads", "id (PK), user_id (FK -> users.id), campaign_id (FK), lead_name, 15 pre-call features, actual_outcome, timestamps"],
            ["predictions", "id (PK), lead_id (FK -> leads.id CASCADE), predicted_class, positive_probability, priority, cluster_id, segment_label, model_version, predicted_at"],
            ["campaigns", "id (PK), user_id (FK -> users.id), campaign_name, campaign_type, target_audience, created_at"],
        ],
    )

    # 14. Application Features
    _add_heading(doc, "14. Application Features", 1)
    doc.add_paragraph(
        "Implemented modules include Authentication & Profile settings, live SQLite Executive Dashboard, Lead CRUD with "
        "search/filter and prediction history, AI Lead Scoring page & JSON API, CSV Batch Scoring with download, "
        "K-Means Customer Segmentation, Model Analytics, Smart Follow-up Assistant, and Marketing Content Assistant."
    )

    # 15. Security
    _add_heading(doc, "15. Security", 1)
    for sec in [
        "Password hashing via Werkzeug (`generate_password_hash` / `check_password_hash`); zero plaintext passwords.",
        "Session protection via Flask-Login (`HttpOnly`, `SameSite=Lax` cookies) and CSRF protection via Flask-WTF.",
        "Strict per-user ownership checks (`user_id == current_user.id`) on every lead read, edit, delete, and prediction route.",
        "Server-side schema/bounds validation, 5 MB file-size cap, `.csv` extension check, and `secure_filename` sanitization.",
        "Environment-based `SECRET_KEY` and `.gitignore` excluding `.env`, virtualenvs, and local SQLite files.",
    ]:
        doc.add_paragraph(sec, style="List Bullet")

    # 16. Screenshots
    _add_heading(doc, "16. Application Screenshots", 1)
    pngs = sorted(SCREENSHOTS_DIR.glob("*.png")) if SCREENSHOTS_DIR.exists() else []
    if pngs:
        for png in pngs:
            doc.add_picture(str(png), width=Inches(5.8))
            p = doc.add_paragraph(f"Screenshot: {png.name}")
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    else:
        doc.add_paragraph(
            "No live browser PNG screenshots were pre-packaged in `screenshots/`. To attach live screenshots before final "
            "PDF export, run `python app.py`, capture the views listed in `screenshots/README.md`, and re-run "
            "`python docs/generate_docs.py`. Actual ML evaluation plots generated during training are embedded in Section 12."
        )

    # 17. Limitations
    _add_heading(doc, "17. Limitations", 1)
    doc.add_paragraph(
        "The predictive model is trained on Portuguese banking term-deposit campaign data and serves as a proxy "
        "demonstration of lead-scoring methodology; it has not been validated across all business industries. "
        "Predictions represent statistical propensities rather than guaranteed conversions. The Marketing Content Assistant "
        "uses local structured templates and TF-IDF similarity rather than an external LLM API."
    )

    # 18. Future Enhancements
    _add_heading(doc, "18. Future Enhancements", 1)
    for fut in [
        "Support multi-tenant CRM webhook ingestion and automated retraining pipelines on verified outcome feedback.",
        "Add probability calibration curves (isotonic/Platt scaling) and SHAP local explanations.",
        "Optional opt-in integration with external email/CRM providers and user-configured LLM APIs.",
    ]:
        doc.add_paragraph(fut, style="List Bullet")

    # 19. Conclusion
    _add_heading(doc, "19. Conclusion", 1)
    doc.add_paragraph(
        "LeadPilot AI delivers a complete, verified, and production-structured AI/ML solution for SVC BUILDATHON 2026 "
        "Problem Statement 02, uniting leakage-free Random Forest lead scoring, K-Means segmentation, local TF-IDF "
        "recommendations, and an interactive Flask analytics platform."
    )

    # 20. References
    _add_heading(doc, "20. References", 1)
    for ref in [
        "Moro, S., Laureano, R., & Cortez, P. (2011). Using Data Mining for Bank Direct Marketing: An Application of the CRISP-DM Methodology. ESM'2011.",
        "UCI Machine Learning Repository: Bank Marketing Dataset (ID 222) — https://archive.ics.uci.edu/dataset/222/bank+marketing",
        "Scikit-learn Documentation — https://scikit-learn.org/stable/",
        "Flask & Flask-SQLAlchemy Documentation — https://flask.palletsprojects.com/",
    ]:
        doc.add_paragraph(ref, style="List Bullet")

    OUT_DOCX.parent.mkdir(parents=True, exist_ok=True)
    doc.save(OUT_DOCX)
    print(f"Generated documentation at {OUT_DOCX}")
    return OUT_DOCX


if __name__ == "__main__":
    build_documentation()
