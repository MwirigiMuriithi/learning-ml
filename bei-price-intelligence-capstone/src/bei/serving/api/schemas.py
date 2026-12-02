from __future__ import annotations

from datetime import date
from typing import Literal

from pydantic import BaseModel, Field, field_validator, model_validator


class PricePoint(BaseModel):
    period: date = Field(description="Any date inside the month (monthly models) or week (weekly models)")
    price_kes_kg: float = Field(gt=0, lt=5000, description="Price in KES per kg")


class PredictRequest(BaseModel):
    """Stateless prediction: the client sends recent history."""
    market: str
    commodity: str
    price_type: Literal["wholesale", "retail"] = "wholesale"
    history: list[PricePoint] = Field(min_length=12, max_length=400)
    horizons: list[int] = Field(default=[1, 3], min_length=1, max_length=8)

    @field_validator("horizons")
    @classmethod
    def unique_sorted(cls, v: list[int]) -> list[int]:
        if any(h < 1 for h in v):
            raise ValueError("horizons must be positive")
        return sorted(set(v))

    @model_validator(mode="after")
    def increasing(self):
        ps = [p.period for p in self.history]
        if ps != sorted(ps):
            raise ValueError("history must be ordered oldest to newest")
        return self


class ForecastRequest(BaseModel):
    """Stateful prediction: the service looks up history from its own store."""
    market: str
    commodity: str
    price_type: Literal["wholesale", "retail"] = "wholesale"
    horizons: list[int] | None = Field(default=None, description="Defaults to all supported horizons")
    as_of: date | None = Field(default=None, description="Forecast as if this date were today")


class IntervalForecast(BaseModel):
    horizon: int
    target_period: date
    point: float
    lower_80: float
    upper_80: float
    lower_95: float
    upper_95: float


class ForecastResponse(BaseModel):
    market: str
    commodity: str
    price_type: str
    as_of: date
    unit: str = "KES/kg"
    frequency: str
    model_name: str
    model_version: str
    naive_baseline: float = Field(description="Last observed price; what 'no change' would forecast")
    forecasts: list[IntervalForecast]
    warnings: list[str] = []


class ObservationIn(BaseModel):
    market: str
    commodity: str
    price_type: Literal["wholesale", "retail"] = "wholesale"
    period: date
    price_kes_kg: float = Field(gt=0, lt=5000)
