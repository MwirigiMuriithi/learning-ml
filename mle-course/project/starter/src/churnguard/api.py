"""The prediction service (Lesson 2).  Run with:  uvicorn churnguard.api:app --reload

`create_app(settings)` is an APPLICATION FACTORY: tests (and you) can build an app with custom settings.
"""
import logging
import secrets
import time
import uuid
from contextlib import asynccontextmanager

import pandas as pd
from fastapi import Depends, FastAPI, Header, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException

from .config import Settings
from .data import RAW_NUMERIC
from .monitoring import PredictionLogger
from .schemas import BatchRequest, BatchResponse, CustomerFeatures, PredictionResponse
from .store import ModelStore

logger = logging.getLogger("churnguard")


def risk_band(p: float) -> str:
    return "low" if p < 0.3 else "medium" if p < 0.6 else "high"


def predict_customers(customers: list[CustomerFeatures], model, meta: dict, threshold: float) -> list[PredictionResponse]:
    """Pydantic objects -> DataFrame (exact training column order) -> probabilities -> response objects. (Provided.)"""
    df = pd.DataFrame([c.model_dump() for c in customers])[meta["features"]].copy()
    df[RAW_NUMERIC] = df[RAW_NUMERIC].apply(pd.to_numeric, errors="coerce")      # None -> NaN
    probabilities = model.predict_proba(df)[:, 1]
    return [
        PredictionResponse(
            churn_probability=round(float(p), 4),
            churn_prediction="Yes" if p >= threshold else "No",
            risk_band=risk_band(float(p)),
            threshold=threshold,
            model_name=meta["name"],
            model_version=meta["version"],
        )
        for p in probabilities
    ]


def create_app(settings: Settings | None = None) -> FastAPI:
    settings = settings or Settings()
    logging.basicConfig(level=settings.log_level, format="%(asctime)s %(levelname)s %(name)s: %(message)s")

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        # Load the model ONCE at start-up. If it cannot be loaded, keep running but report 503s.
        # TODO (Milestone 2): set app.state.model and app.state.meta from
        #   ModelStore(settings.store_dir).load(settings.model_name, settings.model_version)  (returns (model, metadata))
        # If loading fails for ANY reason: logger.exception(...) and set both to None. Don't crash the process.
        raise NotImplementedError("TODO (M2): load the model in lifespan")
        app.state.prediction_logger = PredictionLogger(settings.prediction_log_path) if settings.prediction_log_path else None
        yield

    app = FastAPI(title="ChurnGuard", version="1.0.0", description="Churn prediction service", lifespan=lifespan)

    # ------------------------------------------------------------ dependencies
    def get_bundle(request: Request):
        """(model, meta) or HTTP 503 if the model isn't loaded. (Provided.)"""
        model = getattr(request.app.state, "model", None)
        if model is None:
            raise HTTPException(status_code=503, detail="Model is not loaded")
        return model, request.app.state.meta

    def require_api_key(x_api_key: str | None = Header(default=None)):
        """If settings.api_key is configured, the header X-API-Key must match it (constant-time compare);
        otherwise HTTP 401 with detail "Invalid or missing API key". If NO key is configured, allow everything."""
        # TODO (Milestone 2): implement as described above (Lesson 2, Exercise 5). Hint: settings.api_key.get_secret_value()
        pass

    protected = [Depends(require_api_key)]

    # ------------------------------------------------------------ endpoints
    @app.get("/health", tags=["ops"])
    def health(request: Request):
        """200 {"status": "ok", "model_loaded": true, "model_version": "..."} - or 503 {"status": "unhealthy", "model_loaded": false}."""
        raise NotImplementedError("TODO (M2): implement /health")

    @app.get("/model/info", tags=["ops"], dependencies=protected)
    def model_info(bundle=Depends(get_bundle)):
        """Return the keys name, version, created_at, metrics, features from the model's metadata."""
        raise NotImplementedError("TODO (M2): implement /model/info")

    @app.post("/predict", response_model=PredictionResponse, tags=["prediction"], dependencies=protected)
    def predict(customer: CustomerFeatures, request: Request, bundle=Depends(get_bundle)):
        """Predict churn for ONE customer. If a prediction logger is configured (request.app.state.prediction_logger
        is not None), log it with request.state.request_id, the model version, the inputs and the probability."""
        raise NotImplementedError("TODO (M2): implement /predict (logging is Milestone 6)")

    @app.post("/predict/batch", response_model=BatchResponse, tags=["prediction"], dependencies=protected)
    def predict_batch(batch: BatchRequest, request: Request, bundle=Depends(get_bundle)):
        """Predict for MANY customers (<= 500). Output order == input order. Log every prediction like /predict does."""
        raise NotImplementedError("TODO (M2): implement /predict/batch")

    # ------------------------------------------------------------ errors: ONE consistent envelope
    # TODO (Milestone 2): register THREE exception handlers (Lesson 2, section 6):
    #   RequestValidationError  -> 422 {"error": "validation_error", "details": [{"field": "<dotted path without 'body'>", "message": ...}, ...]}
    #                              (for malformed JSON use field "body")
    #   StarletteHTTPException  -> same status code, {"error": "http_error", "message": <detail>}
    #   Exception               -> 500 {"error": "internal_error", "message": "Something went wrong on our side."}  (log the traceback, never leak it)
    pass

    @app.middleware("http")
    async def add_request_metadata(request: Request, call_next):
        """Provided: gives every request an id (also returned as X-Request-ID) and times it."""
        request.state.request_id = request.headers.get("X-Request-ID", uuid.uuid4().hex[:12])
        t0 = time.perf_counter()
        response = await call_next(request)
        response.headers["X-Request-ID"] = request.state.request_id
        response.headers["X-Process-Time-ms"] = f"{(time.perf_counter() - t0) * 1000:.1f}"
        return response

    return app


# The ASGI application that uvicorn serves:  uvicorn churnguard.api:app
app = create_app()
