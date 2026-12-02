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
        try:
            app.state.model, app.state.meta = ModelStore(settings.store_dir).load(settings.model_name, settings.model_version)
            logger.info("loaded %s %s", app.state.meta["name"], app.state.meta["version"])
        except Exception:
            logger.exception("could not load model '%s' from %s", settings.model_name, settings.store_dir)
            app.state.model, app.state.meta = None, None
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
        if settings.api_key is None:
            return
        expected = settings.api_key.get_secret_value()
        if not x_api_key or not secrets.compare_digest(x_api_key, expected):
            raise HTTPException(status_code=401, detail="Invalid or missing API key")

    protected = [Depends(require_api_key)]

    # ------------------------------------------------------------ endpoints
    @app.get("/health", tags=["ops"])
    def health(request: Request):
        """200 {"status": "ok", "model_loaded": true, "model_version": "..."} - or 503 {"status": "unhealthy", "model_loaded": false}."""
        if getattr(request.app.state, "model", None) is None:
            return JSONResponse(status_code=503, content={"status": "unhealthy", "model_loaded": False})
        return {"status": "ok", "model_loaded": True, "model_version": request.app.state.meta["version"]}

    @app.get("/model/info", tags=["ops"], dependencies=protected)
    def model_info(bundle=Depends(get_bundle)):
        """Return the keys name, version, created_at, metrics, features from the model's metadata."""
        _, meta = bundle
        return {k: meta.get(k) for k in ("name", "version", "created_at", "metrics", "features")}

    @app.post("/predict", response_model=PredictionResponse, tags=["prediction"], dependencies=protected)
    def predict(customer: CustomerFeatures, request: Request, bundle=Depends(get_bundle)):
        """Predict churn for ONE customer. If a prediction logger is configured (request.app.state.prediction_logger
        is not None), log it with request.state.request_id, the model version, the inputs and the probability."""
        model, meta = bundle
        result = predict_customers([customer], model, meta, settings.threshold)[0]
        pl = request.app.state.prediction_logger
        if pl is not None:
            pl.log(request.state.request_id, meta["version"], customer.model_dump(), result.churn_probability)
        return result

    @app.post("/predict/batch", response_model=BatchResponse, tags=["prediction"], dependencies=protected)
    def predict_batch(batch: BatchRequest, request: Request, bundle=Depends(get_bundle)):
        """Predict for MANY customers (<= 500). Output order == input order. Log every prediction like /predict does."""
        model, meta = bundle
        results = predict_customers(batch.customers, model, meta, settings.threshold)
        pl = request.app.state.prediction_logger
        if pl is not None:
            for cust, res in zip(batch.customers, results):
                pl.log(request.state.request_id, meta["version"], cust.model_dump(), res.churn_probability)
        return BatchResponse(count=len(results), predictions=results)

    # ------------------------------------------------------------ errors: ONE consistent envelope
    @app.exception_handler(RequestValidationError)
    async def validation_error_handler(request: Request, exc: RequestValidationError):
        details = [
            {"field": "body" if e["type"] == "json_invalid" else ".".join(str(p) for p in e["loc"][1:]), "message": e["msg"]}
            for e in exc.errors()
        ]
        return JSONResponse(status_code=422, content={"error": "validation_error", "details": details})

    @app.exception_handler(StarletteHTTPException)
    async def http_error_handler(request: Request, exc: StarletteHTTPException):
        return JSONResponse(status_code=exc.status_code, content={"error": "http_error", "message": exc.detail})

    @app.exception_handler(Exception)
    async def unexpected_error_handler(request: Request, exc: Exception):
        logger.exception("Unhandled error on %s", request.url.path)
        return JSONResponse(status_code=500, content={"error": "internal_error", "message": "Something went wrong on our side."})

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
