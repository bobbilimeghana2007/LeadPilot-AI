# LeadPilot AI — Intelligent Lead Scoring & Business Growth Automation Platform

**SVC BUILDATHON 2026 | Problem Statement 02 — AI-Powered Business Growth & Marketing Automation Platform**

LeadPilot AI is a full-stack Python/Flask and Machine Learning web application that helps businesses analyze customer and campaign records, predict positive campaign response propensity before outreach, segment customers via unsupervised clustering, generate data-grounded follow-up recommendations, and draft structured marketing assets.

> **Scope & Dataset Attribution:** Initial predictive models are trained on the official [UCI Machine Learning Repository Bank Marketing Dataset](https://archive.ics.uci.edu/dataset/222/bank+marketing) (`data/bank-full.csv`, 45,211 records), predicting **term-deposit subscription (`y`)** as a proxy for marketing campaign conversion. Predictions represent statistical probabilities, not guaranteed conversions, and have not been validated across unrelated industries without domain-specific retraining.

---

## Key Features

1. **Pre-Call AI Lead Scoring (Random Forest Classifier)**
   - Predicts positive-response probability using 15 pre-call features (`duration` is strictly excluded to prevent post-call data leakage).
   - Assigns **High** ($\ge 65\%$), **Medium** ($35\%–65\%$), or **Low** ($< 35\%$) priority tiers.
   - Displays explainable driver insights and held-out permutation feature importance.
2. **Customer Segmentation (K-Means Clustering)**
   - Unsupervised segmentation with `k=2..6` silhouette analysis selecting `k=4` distinct customer segments (`Younger Digital-Channel Prospects`, `Established Senior & Mature Clients`, `High-Touch Active Campaign Leads`, and `Warm Re-Engagement Prospects`).
   - Visualizes cluster sizes, silhouette scores, and 2D PCA separation.
3. **Smart Follow-Up & Marketing Content Assistant (Rule-Based + TF-IDF)**
   - Generates tailored follow-up suggestions based on predicted propensity, contact history, and segment traits (labeled clearly as advisory suggestions).
   - Includes a local **TF-IDF + Cosine Similarity** template matcher (`ml/nlp_assistant.py`) and structured copy generator for marketing emails, promotional SMS, social captions, and follow-ups (no external LLM API).
4. **Full-Stack Workspace, Lead CRUD & SQLite Persistence**
   - Secure registration/login (Werkzeug password hashing, Flask-Login sessions, CSRF protection).
   - Strict per-user data ownership across all Lead CRUD, scoring, prediction history, verified outcome tracking, and Campaign records.
   - Live dashboard KPIs and Chart.js visualizations computed directly from SQLite records.
5. **CSV Upload & Batch Scoring**
   - Validates file extension, 5 MB upload cap, 2,000-row cap, required column schema, and data types.
   - Automatically strips leakage/target columns (`duration`, `y`) before scoring and exports downloadable scored CSV results.

---

## Verified Model Performance (UCI `bank-full.csv`)

### Random Forest Classifier (Held-Out 20% Test Split: 9,043 Records)
- **5-Fold Stratified CV (Training Split Only):** ROC-AUC = `0.7930`, PR-AUC = `0.4380`
- **Held-Out Test Metrics (threshold = 0.50):**
  - **Accuracy:** `0.8590`
  - **Precision (Yes):** `0.4204` | **Recall (Yes):** `0.5416` | **F1-Score:** `0.4734`
  - **ROC-AUC:** `0.8029` | **PR-AUC:** `0.4519`
- **Priority Tier Lift on Held-Out Test Data:**
  - **High ($\ge 65\%$):** 55.01% observed conversion rate (vs. 11.70% dataset base rate)
  - **Medium ($35\%–65\%$):** 16.86% observed conversion rate
  - **Low ($< 35\%$):** 4.59% observed conversion rate

### K-Means Customer Segmentation
- **Selected Clusters:** `k = 4` (Silhouette Score = `0.1610` on 8,000-row sample)
- **Warm Re-Engagement Prospects (Cluster #3):** 18.2% of records, 100% previously contacted, `22.96%` observed subscription rate.
- **High-Touch Active Campaign Leads (Cluster #2):** 3.7% of records, avg 14.76 contacts, `4.41%` observed subscription rate (contact fatigue indicator).

---

## Project Architecture

```text
LeadPilot-AI/
├── app.py                     # Flask app factory, security, error handlers
├── config.py                  # Environment-based configuration
├── requirements.txt
├── .env.example
├── data/
│   ├── bank-full.csv          # UCI Bank Marketing full dataset (45,211 rows)
│   └── bank-names.txt         # Official UCI dataset metadata & citation
├── database/
│   ├── __init__.py
│   └── db.py                  # SQLAlchemy models: User, Lead, Prediction, Campaign
├── ml/
│   ├── preprocessing.py       # Leakage-safe feature engineering & validation
│   ├── train_model.py         # Stratified split, 5-fold CV, Random Forest training
│   ├── evaluate.py            # Metrics, permutation importance, Matplotlib plots
│   ├── customer_segmentation.py # Silhouette analysis, K-Means & PCA plots
│   ├── predict.py             # Single & batch inference + insights
│   └── nlp_assistant.py       # TF-IDF cosine matcher & template generator
├── models/
│   ├── lead_prediction_pipeline.joblib
│   ├── customer_segmentation_pipeline.joblib
│   ├── model_metadata.json
│   └── segmentation_metadata.json
├── routes/
│   ├── auth.py                # Login, registration, logout, profile
│   ├── leads.py               # Lead CRUD, scoring, batch CSV, /api/predict
│   └── main.py                # Dashboard, analytics, segmentation, marketing
├── static/
│   ├── css/style.css
│   ├── js/dashboard.js
│   └── images/ml/             # Generated evaluation & clustering charts
├── templates/                 # Jinja2 HTML templates
├── docs/
│   ├── dataset_report.md
│   ├── model_evaluation.md
│   ├── generate_docs.py
│   └── project_documentation.docx
└── tests/
    ├── test_ml.py
    ├── test_database.py
    └── test_routes.py
```

---

## Setup & Installation

### 1. Create Environment & Install Dependencies
```bash
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
# macOS/Linux:
# source .venv/bin/activate

python -m pip install -r requirements.txt
```

### 2. Configure Environment Variables
Copy `.env.example` to `.env` and set a strong `SECRET_KEY`:
```bash
cp .env.example .env
```

### 3. Verify Dataset & Train Models (Optional if `models/*.joblib` already present)
Ensure `data/bank-full.csv` is present, then run:
```bash
python ml/train_model.py
python ml/customer_segmentation.py
```

### 4. Run the Web Application
```bash
python app.py
```
Open `http://127.0.0.1:5000` in your browser.

### 5. Create an Account & Test Predictions
1. Click **Create an account** on the login page and register your workspace user.
2. From the empty dashboard, click **Load & Score 10 UCI Sample Leads**, **Add First Lead**, or navigate to **AI Lead Scoring** (`/predict`).
3. Visit **Batch CSV Scoring** (`/batch-predict`) to upload a CSV containing the 15 pre-call features and download scored predictions.

### 6. Run Automated Tests
```bash
python -m pytest -v
```

---

## Limitations & Responsible AI Notes
- **Domain Scope:** Trained exclusively on Portuguese banking phone-campaign data (`Moro et al., 2011`). Generalization to SaaS, e-commerce, or B2B industries requires retraining on domain-specific labeled data.
- **No Guarantees:** Predicted probabilities and follow-up recommendations are decision-support aids, not guaranteed business outcomes.
- **Template-Based Marketing Assistant:** Marketing copy generation uses deterministic templates paired with local Scikit-learn TF-IDF cosine-similarity matching rather than an external generative AI service.
