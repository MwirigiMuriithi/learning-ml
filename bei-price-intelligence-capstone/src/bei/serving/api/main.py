"""FastAPI app factory. Run with:  uvicorn bei.serving.api.main:create_app --factory --port 8000"""
from __future__ import annotations

import logging
import uuid
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException

from bei import __version__
from bei.config import Settings, get_settings
from bei.serving.api.routes import health, meta, monitoring, predict
from bei.serving.registry import ModelRegistry

log = logging.getLogger("bei.api")


def create_app(model_dir: str | None = None, settings: Settings | None = None) -> FastAPI:
    settings = settings or get_settings()
    logging.basicConfig(level=settings.log_level)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.settings = settings
        app.state.registry = ModelRegistry.load(model_dir or settings.model_dir)   # fail fast on a bad artifact
        log.info("loaded model %s %s", app.state.registry.name, app.state.registry.version)
        yield

    app = FastAPI(title="Bei: Kenya Food Price Intelligence", version=__version__, lifespan=lifespan,
                  description="Short-term food price forecasts with uncertainty. Forecasts are statistical "
                              "estimates, not guarantees or financial advice.")
    origins = [o.strip() for o in settings.allowed_origins.split(",") if o.strip()]
    app.add_middleware(CORSMiddleware, allow_origins=origins, allow_methods=["GET", "POST"], allow_headers=["*"])

    @app.middleware("http")
    async def request_id(request: Request, call_next):
        request.state.request_id = request.headers.get("x-request-id", str(uuid.uuid4()))
        response = await call_next(request)
        response.headers["x-request-id"] = request.state.request_id
        return response

    def _body(request: Request, error: str, message, **extra) -> dict:
        return {"error": error, "message": message, "request_id": getattr(request.state, "request_id", None), **extra}

    @app.exception_handler(StarletteHTTPException)
    async def http_error(request: Request, exc: StarletteHTTPException):
        d = exc.detail
        body = _body(request, d.get("error", "http_error"), d.get("message", ""),
                     **{k: v for k, v in d.items() if k not in ("error", "message")}) if isinstance(d, dict) \
            else _body(request, "http_error", d)
        return JSONResponse(status_code=exc.status_code, content=body)

    @app.exception_handler(RequestValidationError)
    async def validation_error(request: Request, exc: RequestValidationError):
        errs = [{"loc": [str(x) for x in e["loc"]], "msg": e["msg"], "type": e["type"]} for e in exc.errors()]
        return JSONResponse(status_code=422, content=_body(request, "validation_error", "Invalid request", details=errs))

    @app.exception_handler(Exception)
    async def unhandled(request: Request, exc: Exception):
        log.exception("unhandled error request_id=%s", getattr(request.state, "request_id", "-"))
        return JSONResponse(status_code=500, content=_body(request, "internal_error", "Unexpected server error."))

    for r in (health.router, meta.router, predict.router, monitoring.router):
        app.include_router(r)
    return app
