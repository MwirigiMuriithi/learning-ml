from __future__ import annotations

from datetime import date

import pandas as pd
from fastapi import APIRouter, Query, Request

router = APIRouter(prefix="/v1", tags=["metadata"])


@router.get("/meta")
def meta(request: Request) -> dict:
    m = request.app.state.registry.meta
    keys = ["model_name", "version", "kind", "selection_reason", "trained_at", "git_sha", "frequency", "horizons",
            "main_horizon", "train_window", "locked_test_after", "backtest", "backtest_naive", "locked_test"]
    out = {k: m[k] for k in keys}
    out["n_series"] = len(m["supported_series"])
    out["commodities"] = sorted({s["commodity"] for s in m["supported_series"]})
    out["markets"] = sorted({s["market"] for s in m["supported_series"]})
    return out


@router.get("/series")
def series(request: Request, commodity: str | None = None, market: str | None = None,
           limit: int = Query(100, ge=1, le=1000), offset: int = Query(0, ge=0)) -> dict:
    items = request.app.state.registry.meta["supported_series"]
    if commodity:
        items = [s for s in items if s["commodity"] == commodity]
    if market:
        items = [s for s in items if s["market"] == market]
    return {"total": len(items), "items": items[offset: offset + limit]}


@router.get("/history")
def history(request: Request, market: str, commodity: str, price_type: str = "wholesale",
            from_period: date | None = None, to_period: date | None = None) -> dict:
    h = request.app.state.registry.history
    h = h[(h["market"] == market) & (h["commodity"] == commodity) & (h["price_type"] == price_type)]
    if from_period:
        h = h[h["period"] >= pd.Timestamp(from_period)]
    if to_period:
        h = h[h["period"] <= pd.Timestamp(to_period)]
    h = h.dropna(subset=["price"]).sort_values("period")
    return {"market": market, "commodity": commodity, "price_type": price_type, "unit": "KES/kg",
            "points": [{"period": p.date(), "price_kes_kg": round(float(v), 3)} for p, v in zip(h["period"], h["price"])]}
