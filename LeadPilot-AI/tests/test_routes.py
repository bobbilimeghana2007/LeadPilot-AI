"""End-to-end Flask route, security, ownership, and API tests."""
from __future__ import annotations

import io
import pytest

from app import create_app
from config import TestingConfig
from database import Lead, User, db


@pytest.fixture()
def client():
    app = create_app(TestingConfig)
    with app.app_context():
        db.create_all()
        yield app.test_client()
        db.session.remove()
        db.drop_all()


def _register(client, username="user_a", email="a@example.com", password="Password123"):
    return client.post(
        "/register",
        data={
            "username": username,
            "email": email,
            "full_name": f"Full {username}",
            "company_name": "Acme Corp",
            "password": password,
            "confirm_password": password,
        },
        follow_redirects=True,
    )


def _logout(client):
    return client.post("/logout", follow_redirects=True)


def _login(client, username="user_a", password="Password123"):
    return client.post(
        "/login",
        data={"username": username, "password": password},
        follow_redirects=True,
    )


def test_protected_routes_require_auth(client):
    for path in ["/dashboard", "/leads", "/predict", "/analytics", "/segmentation", "/marketing", "/batch-predict", "/profile"]:
        resp = client.get(path, follow_redirects=False)
        assert resp.status_code == 302
        assert "/login" in resp.headers["Location"]


def test_auth_lead_crud_scoring_and_ownership_isolation(client):
    # Register User A and verify dashboard starts with 0 leads
    res = _register(client, "alice", "alice@example.com")
    assert res.status_code == 200
    assert b"Your Workspace Has No Leads Yet" in res.data

    # Add a lead for Alice (auto-scored by Random Forest + K-Means)
    res = client.post(
        "/leads/add",
        data={
            "lead_name": "Clara Lead",
            "lead_email": "clara@example.com",
            "age": "45",
            "job": "management",
            "marital": "married",
            "education": "tertiary",
            "default": "no",
            "balance": "4200",
            "housing": "no",
            "loan": "no",
            "contact": "cellular",
            "day": "12",
            "month": "mar",
            "campaign": "1",
            "pdays": "90",
            "previous": "2",
            "poutcome": "success",
        },
        follow_redirects=True,
    )
    assert res.status_code == 200
    assert b"Clara Lead" in res.data
    assert b"Latest AI Propensity Score" in res.data

    # Record verified outcome & verify dashboard stats endpoint updates dynamically
    with client.application.app_context():
        clara = Lead.query.filter_by(lead_name="Clara Lead").first()
        assert clara is not None
        clara_id = clara.id

    res = client.post(f"/leads/{clara_id}/outcome", data={"actual_outcome": "yes"}, follow_redirects=True)
    assert res.status_code == 200

    stats_resp = client.get("/api/dashboard-stats")
    assert stats_resp.status_code == 200
    stats = stats_resp.get_json()
    assert stats["total_leads"] == 1
    assert stats["verified_count"] == 1
    assert stats["actual_positives"] == 1
    assert stats["conversion_rate_pct"] == 100.0

    # Edit lead and verify prediction history increments to 2
    res = client.post(
        f"/leads/{clara_id}/edit",
        data={
            "lead_name": "Clara Lead Updated",
            "lead_email": "clara@example.com",
            "age": "46",
            "job": "management",
            "marital": "married",
            "education": "tertiary",
            "default": "no",
            "balance": "5000",
            "housing": "no",
            "loan": "no",
            "contact": "cellular",
            "day": "12",
            "month": "mar",
            "campaign": "1",
            "pdays": "90",
            "previous": "2",
            "poutcome": "success",
        },
        follow_redirects=True,
    )
    assert res.status_code == 200
    assert b"Prediction History (2)" in res.data

    # Logout Alice, register Bob, and verify Bob CANNOT view/edit/delete Alice's lead
    _logout(client)
    _register(client, "bob", "bob@example.com")

    assert client.get(f"/leads/{clara_id}").status_code == 404
    assert client.post(f"/leads/{clara_id}/delete").status_code == 404
    assert client.post(f"/leads/{clara_id}/score").status_code == 404

    bob_stats = client.get("/api/dashboard-stats").get_json()
    assert bob_stats["total_leads"] == 0

    # Log back in as Alice and delete lead
    _logout(client)
    _login(client, "alice")
    del_res = client.post(f"/leads/{clara_id}/delete", follow_redirects=True)
    assert del_res.status_code == 200
    assert client.get("/api/dashboard-stats").get_json()["total_leads"] == 0


def test_api_predict_batch_csv_and_marketing(client):
    _register(client, "tester", "tester@example.com")

    # Invalid JSON payload
    bad_resp = client.post("/api/predict", json={"age": 12, "job": "invalid_job"})
    assert bad_resp.status_code == 400

    # Valid JSON prediction
    good_resp = client.post(
        "/api/predict",
        json={
            "age": 38,
            "job": "technician",
            "marital": "single",
            "education": "tertiary",
            "default": "no",
            "balance": 1800,
            "housing": "no",
            "loan": "no",
            "contact": "cellular",
            "day": 14,
            "month": "may",
            "campaign": 1,
            "pdays": -1,
            "previous": 0,
            "poutcome": "unknown",
        },
    )
    assert good_resp.status_code == 200
    data = good_resp.get_json()
    assert "positive_probability" in data
    assert data["priority"] in {"High", "Medium", "Low"}

    # Batch CSV upload (including duration & y to confirm they are stripped safely)
    csv_body = (
        "age,job,marital,education,default,balance,housing,loan,contact,day,month,duration,campaign,pdays,previous,poutcome,y\n"
        "35,management,single,tertiary,no,2500,no,no,cellular,15,mar,500,1,90,2,success,yes\n"
        "50,blue-collar,married,secondary,no,300,yes,no,unknown,20,may,100,4,-1,0,unknown,no\n"
    ).encode("utf-8")
    batch_res = client.post(
        "/batch-predict",
        data={"csv_file": (io.BytesIO(csv_body), "leads.csv")},
        content_type="multipart/form-data",
        follow_redirects=True,
    )
    assert batch_res.status_code == 200
    assert b"Batch Results Preview" in batch_res.data

    dl_res = client.get("/batch-predict/download")
    assert dl_res.status_code == 200
    assert b"positive_probability" in dl_res.data
    assert b"duration" not in dl_res.data.splitlines()[0]

    # Marketing assistant & analytics/segmentation pages render cleanly
    assert client.get("/analytics").status_code == 200
    assert client.get("/segmentation").status_code == 200
    mkt_res = client.post(
        "/marketing",
        data={
            "action": "generate",
            "purpose": "Customer Retention",
            "target_audience": "Warm Prospects",
            "product_service": "Smart Savings",
            "tone": "professional",
        },
        follow_redirects=True,
    )
    assert mkt_res.status_code == 200
    assert b"Generated Marketing Copy" in mkt_res.data


def test_all_remaining_pages_and_sample_import(client):
    assert client.get("/login").status_code == 200
    assert client.get("/register").status_code == 200

    _register(client, "nav_user", "nav@example.com")

    # Import 10 UCI sample leads from bank.csv
    imp_res = client.post("/leads/import-sample", follow_redirects=True)
    assert imp_res.status_code == 200
    assert b"UCI Sample Lead #1" in imp_res.data

    # Leads list search & filter
    leads_res = client.get("/leads?q=Sample")
    assert leads_res.status_code == 200
    assert b"UCI Sample Lead" in leads_res.data

    # Interactive /predict page (GET and POST with save_lead=1)
    assert client.get("/predict").status_code == 200
    pred_res = client.post(
        "/predict",
        data={
            "age": "42",
            "job": "management",
            "marital": "married",
            "education": "tertiary",
            "default": "no",
            "balance": "3500",
            "housing": "no",
            "loan": "no",
            "contact": "cellular",
            "day": "15",
            "month": "mar",
            "campaign": "1",
            "pdays": "90",
            "previous": "2",
            "poutcome": "success",
            "save_lead": "1",
            "lead_name": "Saved Predict Lead",
            "lead_email": "saved@example.com",
        },
        follow_redirects=True,
    )
    assert pred_res.status_code == 200
    assert b"Prediction Result" in pred_res.data
    assert b"View Saved Lead" in pred_res.data

    # Profile GET & update
    assert client.get("/profile").status_code == 200
    prof_res = client.post(
        "/profile",
        data={
            "action": "update_profile",
            "full_name": "Updated Name",
            "email": "nav@example.com",
            "company_name": "Updated Org",
        },
        follow_redirects=True,
    )
    assert prof_res.status_code == 200
    assert b"Profile details updated" in prof_res.data

    # Marketing JSON API
    api_mkt = client.post(
        "/api/marketing/generate",
        json={"purpose": "Growth", "product_service": "Term Deposit", "tone": "friendly"},
    )
    assert api_mkt.status_code == 200
    assert "outputs" in api_mkt.get_json()

