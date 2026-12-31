"""
ResolveIQ prediction API.

Run from the project root:
    uvicorn predict:app --reload

Interactive API documentation:
    http://127.0.0.1:8000/docs
"""

import json
from pathlib import Path
from typing import Literal

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field


BASE_DIR = Path(__file__).resolve().parent
ARTIFACTS_DIR = BASE_DIR / "artifacts"

REGRESSION_PATH = ARTIFACTS_DIR / "regression_model.joblib"
CLASSIFICATION_PATH = ARTIFACTS_DIR / "classification_model.joblib"
METADATA_PATH = ARTIFACTS_DIR / "metadata.json"

app = FastAPI(
    title="ResolveIQ API",
    description=(
        "Predicts IT ticket resolution time and estimates the probability "
        "of extended resolution. Predictions are experimental decision "
        "support and must be reviewed by a human."
    ),
    version="1.0.0",
)


def load_artifacts():
    """Load trained pipelines and metadata once when the API starts."""
    missing = [
        str(path)
        for path in (REGRESSION_PATH, CLASSIFICATION_PATH, METADATA_PATH)
        if not path.is_file()
    ]
    if missing:
        raise RuntimeError(
            "Required model artefacts are missing: " + ", ".join(missing)
        )

    regression = joblib.load(REGRESSION_PATH)
    classification = joblib.load(CLASSIFICATION_PATH)
    with METADATA_PATH.open("r", encoding="utf-8") as file:
        metadata = json.load(file)

    return regression, classification, metadata


try:
    regression_model, classification_model, metadata = load_artifacts()
    ARTIFACTS_LOADED = True
    LOAD_ERROR = None
except Exception as exc:
    regression_model = None
    classification_model = None
    metadata = {}
    ARTIFACTS_LOADED = False
    LOAD_ERROR = str(exc)


class TicketRequest(BaseModel):
    issue_type: Literal["Ticket", "Service", "HD Service"]
    issue_priority: str = Field(
        min_length=1,
        description="Priority value, for example Medium, High, Highest or Low.",
    )
    issue_proj: str = Field(
        min_length=1,
        description="Project key/name as represented in the source dataset.",
    )
    created_month: int = Field(ge=1, le=12)
    created_day_of_week: int = Field(ge=0, le=6)
    created_hour: int = Field(ge=0, le=23)
    created_is_weekend: int = Field(ge=0, le=1)


class TicketPrediction(BaseModel):
    predicted_resolution_hours: float
    extended_resolution_probability: float
    extended_resolution_risk: Literal["High", "Not high"]
    classification_probability_threshold: float
    extended_resolution_definition_hours: float
    warning: str


@app.get("/health")
def health():
    """Report whether the API and model artefacts are ready."""
    return {
        "status": "ok" if ARTIFACTS_LOADED else "error",
        "models_loaded": ARTIFACTS_LOADED,
        "detail": "Models are ready." if ARTIFACTS_LOADED else LOAD_ERROR,
    }


@app.post("/predict", response_model=TicketPrediction)
def predict(ticket: TicketRequest):
    """Return resolution-time and extended-resolution predictions."""
    if not ARTIFACTS_LOADED:
        raise HTTPException(
            status_code=503,
            detail=f"Model artefacts are not available: {LOAD_ERROR}",
        )

    features = pd.DataFrame(
        [
            {
                "issue_type": ticket.issue_type,
                "issue_priority": ticket.issue_priority.strip(),
                "issue_proj": ticket.issue_proj.strip(),
                "created_month": ticket.created_month,
                "created_day_of_week": ticket.created_day_of_week,
                "created_hour": ticket.created_hour,
                "created_is_weekend": ticket.created_is_weekend,
            }
        ],
        columns=metadata["features"],
    )

    try:
        predicted_hours = float(regression_model.predict(features)[0])
        probability = float(classification_model.predict_proba(features)[0, 1])
    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail=f"Prediction failed: {exc}",
        ) from exc

    # Resolution duration cannot be negative; clamp any negative extrapolation.
    predicted_hours = max(0.0, predicted_hours)
    probability_threshold = float(
        metadata["classification_probability_threshold"]
    )
    resolution_threshold = float(metadata["resolution_threshold_hours"])

    return TicketPrediction(
        predicted_resolution_hours=round(predicted_hours, 2),
        extended_resolution_probability=round(probability, 4),
        extended_resolution_risk=(
            "High" if probability >= probability_threshold else "Not high"
        ),
        classification_probability_threshold=probability_threshold,
        extended_resolution_definition_hours=round(resolution_threshold, 2),
        warning=(
            "Experimental decision support only. The extended-resolution "
            "threshold is derived from training data, not an official SLA. "
            "Review predictions before taking action."
        ),
    )
