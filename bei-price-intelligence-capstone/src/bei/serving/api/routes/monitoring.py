from __future__ import annotations

import pandas as pd
from fastapi import APIRouter, Depends, Header, HTTPException, Query, Request

from bei.monitoring import store
from bei.monitoring.drift import drift_report
from bei.monitoring.performance import rolling_performance
from bei.serving.api.schemas import ObservationIn
from bei.timeutils import to_period_start

router = APIRouter(prefix="/v1", tags=["monitoring"])


def require_key(request: Request, x_api_key: str | None = Header(default=None)) -> None:
    key = request.app.state.settings.api_key
    if key and x_api_key != key:
        raise HTTPException(401, detail={"error": "unauthorized", "message": "Missing or wrong X-API-Key"})


@router.post("/observations", status_code=201, dependencies=[Depends(require_key)],
             summary="Submit an actual observed price (feeds live performance monitoring)")
def add_observation(body: ObservationIn, request: Request) -> dict:
    reg, settings = request.app.state.registry, request.app.state.settings
    if (body.market, body.commodity, body.price_type) not in reg.supported:
        raise HTTPException(422, detail={"error": "unsupported_series", "examples": reg.examples()})
    period = to_period_start(pd.Series([pd.Timestamp(body.period)]), reg.cfg.frequency).iloc[0].date()
    store.append(settings.log_dir, "observations", [{
        "logged_at": pd.Timestamp.now(tz="UTC").isoformat(), "market": body.market, "commodity": body.commodity,
        "price_type": body.price_type, "period": str(period), "price_kes_kg": body.price_kes_kg}])
    return {"status": "recorded", "period": period}


@router.get("/monitoring/drift")
def drift(request: Request) -> dict:
    mon = request.app.state.registry.cfg.monitoring
    return drift_report(request.app.state.registry.history, mon.get("recent_periods", 12),
                        mon.get("psi_warn", 0.10), mon.get("psi_alert", 0.25))


@router.get("/monitoring/performance")
def performance(request: Request, last_n: int | None = Query(None, ge=1)) -> dict:
    s, mon = request.app.state.settings, request.app.state.registry.cfg.monitoring
    return rolling_performance(store.read(s.log_dir, "predictions"), store.read(s.log_dir, "observations"), last_n,
                               mon.get("perf_min_pairs", 20), mon.get("rmae_alert", 1.0),
                               mon.get("coverage_low", 0.65), mon.get("coverage_high", 0.95))
