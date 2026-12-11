
import time
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel

from task1 import load_model, predict, MODEL_PATH
from task6_monitoring import log_request


# Load the model once during startup
@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.model = load_model()
    print("Model loaded successfully.")
    print("Request monitoring enabled.")

    yield

    app.state.model = None


app = FastAPI(
    title="Fashion-MNIST Prediction API",
    description="CNN deployment with request monitoring",
    version="1.1.0",
    lifespan=lifespan
)


class PredictionRequest(BaseModel):
    image: list[list[float]]


class PredictionResponse(BaseModel):
    prediction: int
    class_name: str
    confidence: float
    probabilities: list[float]


# Record the request start time
@app.middleware("http")
async def request_timer(request: Request, call_next):
    request.state.start_time = time.perf_counter()
    return await call_next(request)


# Handle invalid request formats
@app.exception_handler(RequestValidationError)
async def validation_error_handler(
    request: Request,
    exc: RequestValidationError
):
    message = "Invalid input. Provide a 28 x 28 numeric image."

    if request.url.path == "/predict":
        latency = (
            time.perf_counter() - request.state.start_time
        ) * 1000

        body = exc.body

        image = (
            body.get("image")
            if isinstance(body, dict)
            else None
        )

        log_request(
            image=image,
            result=None,
            latency_ms=latency,
            status_code=400,
            error=message
        )

    return JSONResponse(
        status_code=400,
        content={"detail": message}
    )


@app.get("/")
def home():
    return {
        "message": "Fashion-MNIST Prediction API",
        "documentation": "/docs"
    }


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
        "device": "CPU",
        "monitoring": "enabled"
    }


@app.post("/predict", response_model=PredictionResponse)
def predict_image(
    data: PredictionRequest,
    request: Request
):
    result = None
    status_code = 200
    error_message = None

    try:
        result = predict(
            app.state.model,
            data.image
        )

        return result

    except (ValueError, TypeError, OverflowError) as error:
        status_code = 400
        error_message = str(error)

        raise HTTPException(
            status_code=400,
            detail=error_message
        ) from error

    except Exception:
        status_code = 500
        error_message = "Internal prediction error"

        raise HTTPException(
            status_code=500,
            detail=error_message
        )

    finally:
        latency = (
            time.perf_counter() - request.state.start_time
        ) * 1000

        log_request(
            image=data.image,
            result=result,
            latency_ms=latency,
            status_code=status_code,
            error=error_message
        )
