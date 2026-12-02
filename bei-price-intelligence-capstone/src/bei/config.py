"""Typed configuration loaded from configs/*.yaml (+ environment settings for the API)."""
from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, Field
from pydantic_settings import BaseSettings, SettingsConfigDict

from bei.timeutils import PANDAS_FREQ

REPO_ROOT = Path(__file__).resolve().parents[2]


class CommodityRule(BaseModel):
    include: list[str]
    exclude: list[str] = []


class FreqSettings(BaseModel):
    horizons: list[int]
    main_horizon: int
    season_period: int
    lags: list[int]
    rolls: list[int]
    mom_period: int
    min_train_periods: int
    step: int
    test_periods: int
    locked_test_periods: int
    min_series_periods: int
    max_ffill: int
    max_trailing_gap: int


class Selection(BaseModel):
    min_improvement: float = 0.03
    baselines: list[str] = ["naive", "seasonal_naive"]
    interval_levels: list[float] = [0.8, 0.95]


class Config(BaseModel):
    frequency: Literal["M", "W"]
    currency: str = "KES"
    price_types: list[str] = ["wholesale", "retail"]
    commodities: dict[str, CommodityRule]
    market_aliases: dict[str, str] = {}
    markets: list[str] = []
    outlier_log_threshold: float = 0.7
    fs: FreqSettings
    min_completeness: float = 0.8
    seed: int = 42
    models: dict[str, dict] = {}
    selection: Selection = Selection()
    monitoring: dict = Field(default_factory=dict)

    @property
    def pandas_freq(self) -> str:
        return PANDAS_FREQ[self.frequency]


def config_dir() -> Path:
    return Path(os.getenv("BEI_CONFIG_DIR", REPO_ROOT / "configs"))


def _read(name: str) -> dict:
    with open(config_dir() / name, encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def load_config(frequency: str | None = None) -> Config:
    series, model, monitoring = _read("series.yaml"), _read("model.yaml"), _read("monitoring.yaml")
    freq = frequency or series["frequency"]
    return Config(
        frequency=freq,
        currency=series.get("currency", "KES"),
        price_types=series.get("price_types", ["wholesale", "retail"]),
        commodities=series["commodities"],
        market_aliases={k.lower(): v for k, v in (series.get("market_aliases") or {}).items()},
        markets=series.get("markets") or [],
        outlier_log_threshold=series.get("outlier_log_threshold", 0.7),
        fs=model["frequency_settings"][freq],
        min_completeness=model.get("min_completeness", 0.8),
        seed=model.get("seed", 42),
        models=model.get("models", {}),
        selection=model.get("selection", {}),
        monitoring=monitoring,
    )


class Settings(BaseSettings):
    """API/runtime settings from environment variables (see .env.example)."""

    model_config = SettingsConfigDict(env_prefix="BEI_", env_file=".env", extra="ignore")

    model_dir: str = str(REPO_ROOT / "models" / "champion")
    log_dir: str = str(REPO_ROOT / "logs")
    api_key: str = ""                  # if set, POST /v1/observations requires header X-API-Key
    log_predictions: bool = True
    allowed_origins: str = "*"          # comma-separated; restrict in production
    log_level: str = "INFO"


@lru_cache
def get_settings() -> Settings:
    return Settings()
