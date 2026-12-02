"""Churn prediction service - Lesson 2."""
import hashlib
import json
import logging
import os
import time
import uuid
from contextlib import asynccontextmanager
from pathlib import Path

import joblib
import pandas as pd
from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException

from schemas import (NUMERIC_COLUMNS, BatchRequest, BatchResponse, CustomerFeatures,
                     PredictionResponse)

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
logger = logging.getLogger("churn_api")

# ---- configuration comes from the ENVIRONMENT, never hard-coded (more in Lesson 4) ----
MODEL_DIR = Path(os.getenv("MODEL_DIR", "models/churn/v1.0.0"))
THRESHOLD = float(os.getenv("CHURN_THRESHOLD", "0.5"))


def load_artifact(folder: Path):
    """Load model + metadata, refusing to unpickle a file whose checksum doesn't match."""
    meta = json.loads((folder / "metadata.json").read_text())
    digest = hashlib.sha256((folder / "model.joblib").read_bytes()).hexdigest()
    if digest != meta["sha256"]:
        raise RuntimeError("model.joblib does not match the checksum in metadata.json")
    return joblib.load(folder / "model.joblib"), meta


@asynccontextmanager
async def lifespan(app: FastAPI):
    # STARTUP: runs ONCE, before the first request. The model is loaded here and kept in memory.
    try:
        app.state.model, app.state.meta = load_artifact(MODEL_DIR)
        logger.info("Loaded model %s %s", app.state.meta["name"], app.state.meta["version"])
    except Exception:
        logger.exception("Could not load model from %s", MODEL_DIR)
        app.state.model, app.state.meta = None, None
    yield
    # SHUTDOWN: nothing to clean up here
    logger.info("Shutting down")


app = FastAPI(
    title="Churn Prediction Service",
    version="1.0.0",
    description="Predicts the probability that a telecom customer will churn.",
    lifespan=lifespan,
)


# ----------------------------- dependencies -----------------------------
def get_bundle(request: Request):
    """Return (model, metadata) or answer 503 if the model isn't loaded."""
    model = getattr(request.app.state, "model", None)      # getattr: robust even if startup never ran
    if model is None:
        raise HTTPException(status_code=503, detail="Model is not loaded")
    return model, request.app.state.meta


# ----------------------------- helpers ----------------------------------
def risk_band(p: float) -> str:
    return "low" if p < 0.3 else "medium" if p < 0.6 else "high"


def predict_customers(customers: list[CustomerFeatures], bundle) -> list[PredictionResponse]:
    model, meta = bundle
    df = pd.DataFrame([c.model_dump() for c in customers])
    df = df[meta["features"]].copy()                              # exact training column order
    df[NUMERIC_COLUMNS] = df[NUMERIC_COLUMNS].apply(pd.to_numeric, errors="coerce")  # None -> NaN
    probabilities = model.predict_proba(df)[:, 1]
    return [
        PredictionResponse(
            churn_probability=round(float(p), 4),
            churn_prediction="Yes" if p >= THRESHOLD else "No",
            risk_band=risk_band(float(p)),
            threshold=THRESHOLD,
            model_name=meta["name"],
            model_version=meta["version"],
        )
        for p in probabilities
    ]


# ----------------------------- endpoints --------------------------------
@app.get("/health", tags=["ops"])
def health(request: Request):
    if getattr(request.app.state, "model", None) is None:
        return JSONResponse(status_code=503, content={"status": "unhealthy", "model_loaded": False})
    return {"status": "ok", "model_loaded": True, "model_version": request.app.state.meta["version"]}


@app.get("/model/info", tags=["ops"])
def model_info(bundle=Depends(get_bundle)):
    _, meta = bundle
    return {k: meta.get(k) for k in ("name", "version", "created_at", "metrics", "features", "library_versions")}


@app.post("/predict", response_model=PredictionResponse, tags=["prediction"])
def predict(customer: CustomerFeatures, bundle=Depends(get_bundle)):
    """Predict churn for ONE customer."""
    result = predict_customers([customer], bundle)[0]
    logger.info("predict p=%.3f band=%s", result.churn_probability, result.risk_band)
    return result


@app.post("/predict/batch", response_model=BatchResponse, tags=["prediction"])
def predict_batch(batch: BatchRequest, bundle=Depends(get_bundle)):
    """Predict churn for MANY customers. Output order == input order."""
    results = predict_customers(batch.customers, bundle)
    return BatchResponse(count=len(results), predictions=results)


# ----------------------------- error handling ---------------------------
# One consistent error "envelope" for every failure:  {"error": <code>, "message"/"details": ...}
@app.exception_handler(RequestValidationError)
async def validation_error_handler(request: Request, exc: RequestValidationError):
    details = [
        {
            # loc looks like ("body", "customers", 0, "tenure_months"); drop the leading "body"
            "field": "body" if err["type"] == "json_invalid" else ".".join(str(p) for p in err["loc"][1:]),
            "message": err["msg"],
        }
        for err in exc.errors()
    ]
    return JSONResponse(status_code=422, content={"error": "validation_error", "details": details})


@app.exception_handler(StarletteHTTPException)
async def http_error_handler(request: Request, exc: StarletteHTTPException):
    return JSONResponse(status_code=exc.status_code, content={"error": "http_error", "message": exc.detail})


@app.exception_handler(Exception)
async def unexpected_error_handler(request: Request, exc: Exception):
    logger.exception("Unhandled error on %s", request.url.path)        # full detail goes to OUR logs...
    return JSONResponse(                                                # ...the client gets a safe message
        status_code=500,
        content={"error": "internal_error", "message": "Something went wrong on our side."},
    )


@app.middleware("http")
async def add_request_metadata(request: Request, call_next):
    request_id = request.headers.get("X-Request-ID", uuid.uuid4().hex[:12])
    t0 = time.perf_counter()
    response = await call_next(request)
    response.headers["X-Request-ID"] = request_id
    response.headers["X-Process-Time-ms"] = f"{(time.perf_counter() - t0) * 1000:.1f}"
    return response
