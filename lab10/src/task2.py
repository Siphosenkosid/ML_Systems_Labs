
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel

from task1 import load_model, predict, MODEL_PATH


# Load the model once when the server starts
@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.model = load_model()
    print("Model loaded successfully.")
    yield
    app.state.model = None


app = FastAPI(
    title="Fashion-MNIST Prediction API",
    description="CNN deployment using ONNX Runtime",
    version="1.0.0",
    lifespan=lifespan
)


# Input schema
class PredictionRequest(BaseModel):
    image: list[list[float]]


# Output schema
class PredictionResponse(BaseModel):
    prediction: int
    class_name: str
    confidence: float
    probabilities: list[float]


# Return HTTP 400 instead of the default 422
@app.exception_handler(RequestValidationError)
async def validation_error_handler(
    request: Request,
    exc: RequestValidationError
):
    return JSONResponse(
        status_code=400,
        content={
            "detail": "Invalid input. Provide a 28 x 28 numeric image."
        }
    )


@app.get("/")
def home():
    return {
        "message": "Fashion-MNIST Prediction API",
        "documentation": "/docs"
    }


# Check whether the service is running
@app.get("/health")
def health():
    if app.state.model is None:
        raise HTTPException(
            status_code=503,
            detail="Model is unavailable."
        )

    return {
        "status": "healthy",
        "model_loaded": True,
        "model": MODEL_PATH.name,
        "runtime": "ONNX Runtime",
        "device": "CPU"
    }


# Make a prediction
@app.post("/predict", response_model=PredictionResponse)
def predict_image(data: PredictionRequest):
    try:
        result = predict(
            app.state.model,
            data.image
        )

        return result

    except (ValueError, TypeError, OverflowError) as error:
        raise HTTPException(
            status_code=400,
            detail=str(error)
        ) from error
