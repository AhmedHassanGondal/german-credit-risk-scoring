"""FastAPI service exposing the credit-risk model.

Endpoints
---------
GET  /health    liveness + whether a model is loaded
POST /predict   score a single applicant
GET  /          redirects to the interactive Swagger docs

Run locally:
    uvicorn credit_risk.api:app --reload
"""

from __future__ import annotations

from typing import Optional

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.responses import RedirectResponse
from pydantic import BaseModel, ConfigDict, Field

from credit_risk import config

app = FastAPI(
    title="German Credit Risk Scoring API",
    description="Probability-of-default scoring on the UCI Statlog German Credit data.",
    version="1.0.0",
)

_ARTIFACT: Optional[dict] = None


def _get_artifact() -> dict:
    global _ARTIFACT
    if _ARTIFACT is None:
        if not config.MODEL_PATH.exists():
            raise HTTPException(
                status_code=503,
                detail="Model artifact not found. Run `python -m credit_risk.train`.",
            )
        _ARTIFACT = joblib.load(config.MODEL_PATH)
    return _ARTIFACT


class CreditApplication(BaseModel):
    """One loan applicant. Categorical fields use the decoded, readable labels."""

    checking_status: str = Field("no checking account", examples=["< 0 DM"])
    duration_months: int = Field(12, ge=1, examples=[24])
    credit_history: str = Field("existing paid back duly", examples=["critical / other credits elsewhere"])
    purpose: str = Field("radio/television", examples=["car (new)"])
    credit_amount: float = Field(2000, ge=0, examples=[5951])
    savings_status: str = Field("< 100 DM", examples=["unknown / no savings account"])
    employment_since: str = Field("1 <= ... < 4 years", examples=[">= 7 years"])
    installment_rate: int = Field(2, ge=1, le=4, examples=[4])
    personal_status_sex: str = Field("male: single", examples=["female: divorced/separated/married"])
    other_debtors: str = Field("none", examples=["guarantor"])
    residence_since: int = Field(2, ge=1, le=4, examples=[4])
    property_type: str = Field("car or other", examples=["real estate"])
    age_years: int = Field(35, ge=18, le=100, examples=[67])
    other_installment_plans: str = Field("none", examples=["bank"])
    housing: str = Field("own", examples=["rent"])
    existing_credits: int = Field(1, ge=1, examples=[2])
    job: str = Field("skilled employee / official", examples=["management / self-employed / highly qualified"])
    liable_people: int = Field(1, ge=0, examples=[1])
    telephone: str = Field("none", examples=["yes, registered"])
    foreign_worker: str = Field("yes", examples=["no"])


class PredictionResponse(BaseModel):
    # `model_name` would otherwise collide with pydantic's protected "model_" namespace.
    model_config = ConfigDict(protected_namespaces=())

    default_probability: float
    decision: str  # "approve" or "decline"
    risk_band: str  # "low" / "medium" / "high"
    threshold: float
    model_name: str


def _risk_band(probability: float) -> str:
    if probability < 0.20:
        return "low"
    if probability < 0.50:
        return "medium"
    return "high"


@app.get("/", include_in_schema=False)
def root() -> RedirectResponse:
    return RedirectResponse(url="/docs")


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "model_loaded": config.MODEL_PATH.exists()}


@app.post("/predict", response_model=PredictionResponse)
def predict(application: CreditApplication) -> PredictionResponse:
    artifact = _get_artifact()
    pipeline = artifact["pipeline"]
    threshold = artifact["threshold"]

    X = pd.DataFrame([application.model_dump()])[config.FEATURE_COLUMNS]
    probability = float(pipeline.predict_proba(X)[0, 1])
    decision = "decline" if probability >= threshold else "approve"

    return PredictionResponse(
        default_probability=round(probability, 4),
        decision=decision,
        risk_band=_risk_band(probability),
        threshold=round(float(threshold), 4),
        model_name=artifact.get("model_name", "unknown"),
    )
