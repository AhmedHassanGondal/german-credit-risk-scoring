"""API tests using FastAPI's TestClient.

The model is trained once into the repo's models/ dir so /predict works.
"""

import joblib
import pytest
from fastapi.testclient import TestClient

from credit_risk import config


@pytest.fixture(scope="module")
def client():
    # Ensure an artifact exists (train a fast model if needed).
    if not config.MODEL_PATH.exists():
        from credit_risk.train import train

        train("logistic_regression")
    # Reset the API's lazy cache so it picks up the artifact.
    from credit_risk import api

    api._ARTIFACT = None
    return TestClient(api.app)


def test_health(client):
    response = client.get("/health")
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert body["model_loaded"] is True


def test_predict_defaults(client):
    # Empty body uses the schema defaults — should score successfully.
    response = client.post("/predict", json={})
    assert response.status_code == 200
    body = response.json()
    assert 0.0 <= body["default_probability"] <= 1.0
    assert body["decision"] in {"approve", "decline"}
    assert body["risk_band"] in {"low", "medium", "high"}


def test_predict_high_risk_profile(client):
    risky = {
        "checking_status": "< 0 DM",
        "duration_months": 60,
        "credit_history": "critical / other credits elsewhere",
        "purpose": "business",
        "credit_amount": 15000,
        "savings_status": "< 100 DM",
        "employment_since": "unemployed",
        "installment_rate": 4,
        "age_years": 22,
        "housing": "for free",
    }
    response = client.post("/predict", json=risky)
    assert response.status_code == 200
    assert 0.0 <= response.json()["default_probability"] <= 1.0


def test_predict_validation_error(client):
    # age below the allowed minimum should be rejected by pydantic.
    response = client.post("/predict", json={"age_years": 5})
    assert response.status_code == 422
