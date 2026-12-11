
import json
import time
from pathlib import Path
from contextlib import asynccontextmanager

import joblib
import numpy as np
import pandas as pd

from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel

from deployment_monitoring import log_request


# ============================================================
# PROJECT PATHS
# ============================================================

PROJECT = Path(__file__).resolve().parents[1]

RESULTS = PROJECT / "results"
MODELS = RESULTS / "models"

MODEL_PATH = MODELS / "baseline_model.joblib"
PREPROCESSOR_PATH = MODELS / "preprocessor.joblib"
FEATURE_PATH = RESULTS / "feature_names.json"

THRESHOLD = 0.5


# ============================================================
# MODEL LOADING
# ============================================================

@asynccontextmanager
async def lifespan(app: FastAPI):

    app.state.model = joblib.load(MODEL_PATH)

    app.state.preprocessor = joblib.load(
        PREPROCESSOR_PATH
    )

    with open(
        FEATURE_PATH,
        encoding="utf-8"
    ) as file:

        app.state.features = json.load(file)

    # Verify feature order
    if list(
        app.state.preprocessor.feature_names_in_
    ) != app.state.features:

        raise RuntimeError(
            "Feature order mismatch."
        )

    # Verify model feature count
    if app.state.model.n_features_in_ != len(
        app.state.features
    ):

        raise RuntimeError(
            "Model feature count mismatch."
        )

    # Verify model classes
    if list(app.state.model.classes_) != [0, 1]:

        raise RuntimeError(
            "Unexpected model classes."
        )

    print("=" * 60)
    print("CREDIT CARD FRAUD DETECTION API")
    print("=" * 60)

    print("Fraud detection model loaded.")
    print("Preprocessing pipeline loaded.")
    print("Input features:", len(app.state.features))
    print("Decision threshold:", THRESHOLD)
    print("Request monitoring enabled.")

    yield

    app.state.model = None
    app.state.preprocessor = None

    print("Fraud detection API stopped.")


# ============================================================
# FASTAPI APPLICATION
# ============================================================

app = FastAPI(
    title="Credit Card Fraud Detection API",
    description=(
        "Machine learning prototype for detecting "
        "potentially fraudulent transactions using "
        "Logistic Regression."
    ),
    version="1.1.0",
    lifespan=lifespan
)


# ============================================================
# REQUEST MONITORING MIDDLEWARE
# ============================================================

@app.middleware("http")
async def monitor_failed_requests(
    request: Request,
    call_next
):

    start_time = time.perf_counter()

    response = await call_next(request)

    # Record rejected prediction requests
    if (
        request.url.path == "/predict"
        and response.status_code >= 400
    ):

        latency = (
            time.perf_counter() - start_time
        ) * 1000

        log_request(
            status_code=response.status_code,
            latency_ms=latency
        )

    return response


# ============================================================
# REQUEST AND RESPONSE SCHEMAS
# ============================================================

class TransactionRequest(BaseModel):

    features: dict[str, float]


class PredictionResponse(BaseModel):

    prediction: int
    classification: str
    fraud_probability: float
    legitimate_probability: float
    threshold: float
    latency_ms: float


# ============================================================
# VALIDATION ERROR HANDLER
# ============================================================

@app.exception_handler(RequestValidationError)
async def validation_error_handler(
    request: Request,
    exc: RequestValidationError
):

    return JSONResponse(
        status_code=400,
        content={
            "detail": (
                "Invalid transaction. Provide numeric "
                "values for all required features."
            )
        }
    )


# ============================================================
# HOME ENDPOINT
# ============================================================

@app.get("/")
def home():

    return {
        "project": "Credit Card Fraud Detection",
        "model": "Logistic Regression",
        "documentation": "/docs",
        "status": "running",
        "monitoring": "enabled"
    }


# ============================================================
# HEALTH CHECK ENDPOINT
# ============================================================

@app.get("/health")
def health():

    return {
        "status": "healthy",

        "model_loaded": (
            app.state.model is not None
        ),

        "preprocessor_loaded": (
            app.state.preprocessor is not None
        ),

        "number_of_features": len(
            app.state.features
        ),

        "decision_threshold": THRESHOLD,

        "monitoring_enabled": True
    }


# ============================================================
# INPUT SCHEMA ENDPOINT
# ============================================================

@app.get("/schema")
def schema():

    return {
        "required_features": app.state.features,

        "number_of_features": len(
            app.state.features
        ),

        "input_type": "numeric",

        "classes": {
            "0": "Legitimate",
            "1": "Suspected Fraud"
        }
    }


# ============================================================
# FRAUD PREDICTION ENDPOINT
# ============================================================

@app.post(
    "/predict",
    response_model=PredictionResponse
)
def predict_transaction(data: TransactionRequest):

    start_time = time.perf_counter()

    required = app.state.features
    provided = data.features

    # Check for missing features
    missing = [
        name for name in required
        if name not in provided
    ]

    # Check for unexpected features
    unexpected = [
        name for name in provided
        if name not in required
    ]

    if missing or unexpected:

        raise HTTPException(
            status_code=400,
            detail={
                "message": "Invalid transaction features.",
                "missing_features": missing,
                "unexpected_features": unexpected
            }
        )

    # Convert input to numeric array
    values = np.array(
        [provided[name] for name in required],
        dtype=np.float64
    )

    # Reject NaN and infinity
    if not np.isfinite(values).all():

        raise HTTPException(
            status_code=400,
            detail=(
                "All feature values must be finite."
            )
        )

    # Validate transaction amount
    if provided["Amount"] < 0:

        raise HTTPException(
            status_code=400,
            detail=(
                "Transaction amount cannot be negative."
            )
        )

    # Validate transaction time
    if provided["Time"] < 0:

        raise HTTPException(
            status_code=400,
            detail=(
                "Transaction time cannot be negative."
            )
        )

    # Preserve the original training feature order
    transaction = pd.DataFrame(
        [values],
        columns=required
    )

    # Apply the saved preprocessing pipeline
    processed = app.state.preprocessor.transform(
        transaction
    )

    # Validate preprocessed values
    if not np.isfinite(processed).all():

        raise HTTPException(
            status_code=400,
            detail="Invalid preprocessed transaction."
        )

    # Generate prediction probabilities
    probabilities = app.state.model.predict_proba(
        processed
    )[0]

    legitimate_probability = float(
        probabilities[0]
    )

    fraud_probability = float(
        probabilities[1]
    )

    # Preserve original baseline prediction logic
    prediction = int(
        app.state.model.predict(processed)[0]
    )

    classification = (
        "Suspected Fraud"
        if prediction == 1
        else "Legitimate"
    )

    # Calculate prediction latency
    latency = (
        time.perf_counter() - start_time
    ) * 1000

    # Record successful prediction
    log_request(
        status_code=200,
        latency_ms=latency,
        features=provided,
        prediction=prediction,
        classification=classification,
        fraud_probability=fraud_probability
    )

    # Return prediction response
    return {
        "prediction": prediction,

        "classification": classification,

        "fraud_probability": fraud_probability,

        "legitimate_probability": legitimate_probability,

        "threshold": THRESHOLD,

        "latency_ms": round(latency, 4)
    }
