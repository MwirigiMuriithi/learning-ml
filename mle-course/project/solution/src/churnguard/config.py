"""Typed configuration. Every value can be overridden by a CHURNGUARD_* environment variable.

Example:  CHURNGUARD_THRESHOLD=0.6 CHURNGUARD_API_KEY=secret uvicorn churnguard.api:app
"""
from pathlib import Path
from typing import Literal

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    # protected_namespaces=() lets us use field names that start with "model_"
    model_config = SettingsConfigDict(env_prefix="CHURNGUARD_", extra="ignore", protected_namespaces=())

    store_dir: Path = Path("artifacts")
    model_name: str = "churn"
    model_version: str = "current"
    threshold: float = Field(0.5, ge=0.0, le=1.0)
    api_key: SecretStr | None = None
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR"] = "INFO"
    prediction_log_path: Path | None = None
