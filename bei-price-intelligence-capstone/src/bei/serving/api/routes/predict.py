from __future__ import annotations

import pandas as pd
from fastapi import APIRouter, HTTPException, Request

from bei.monitoring import store
from bei.serving.api.schemas import ForecastRequest, ForecastResponse, PredictRequest
from bei.serving.predictor import InputError, forecast_series

router = APIRouter(prefix="/v1", tags=["forecast"])


def _run(request: Request, market, commodity, price_type, periods, prices, horizons) -> ForecastResponse:
    reg, settings = request.app.state.registry, request.app.state.settings
    try:
        res = forecast_series(reg, market, commodity, price_type, periods, prices, horizons)
    except InputError as e:
        detail = {"error": "unsupported_series", "message": "This (market, commodity, price_type) is not supported.",
                  "examples": reg.examples()} if str(e) == "unsupported_series" else {"error": "invalid_input", "message": str(e)}
        raise HTTPException(422, detail=detail) from e
    if settings.log_predictions:
        store.append(settings.log_dir, "predictions", [
            {"logged_at": pd.Timestamp.now(tz="UTC").isoformat(), "request_id": getattr(request.state, "request_id", None),
             "market": market, "commodity": commodity, "price_type": price_type, "as_of": str(res["as_of"]),
             "horizon": f["horizon"], "target_period": str(f["target_period"]), "point": f["point"],
             "lower_80": f["lower_80"], "upper_80": f["upper_80"], "lower_95": f["lower_95"], "upper_95": f["upper_95"],
             "last_price": res["last_price"], "model_version": reg.version} for f in res["forecasts"]])
    return ForecastResponse(market=market, commodity=commodity, price_type=price_type, as_of=res["as_of"],
                            frequency=reg.cfg.frequency, model_name=reg.name, model_version=reg.version,
                            naive_baseline=res["last_price"], forecasts=res["forecasts"], warnings=res["warnings"])


@router.post("/predict", response_model=ForecastResponse, summary="Stateless forecast from supplied history")
def predict(body: PredictRequest, request: Request) -> ForecastResponse:
    return _run(request, body.market, body.commodity, body.price_type,
                [p.period for p in body.history], [p.price_kes_kg for p in body.history], body.horizons)


@router.post("/forecast", response_model=ForecastResponse, summary="Forecast from the service's own history")
def forecast(body: ForecastRequest, request: Request) -> ForecastResponse:
    reg = request.app.state.registry
    h = reg.history
    h = h[(h["market"] == body.market) & (h["commodity"] == body.commodity) & (h["price_type"] == body.price_type)]
    h = h.dropna(subset=["price"])
    if body.as_of:
        h = h[h["period"] <= pd.Timestamp(body.as_of)]
    if h.empty:
        raise HTTPException(422, detail={"error": "unsupported_series", "message": "No history for this series.",
                                         "examples": reg.examples()})
    return _run(request, body.market, body.commodity, body.price_type, list(h["period"]), list(h["price"]),
                body.horizons or reg.horizons)
