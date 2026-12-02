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

    # TODO (Milestone 2): declare the settings below (README -> "Configuration").
    # store_dir: Path = Path("artifacts")            where the model store lives
    # model_name: str = "churn"                       which model to serve
    # model_version: str = "current"                  "current" or an explicit version like "v1.0.0"
    # threshold: float in [0, 1], default 0.5         cut-off for churn_prediction == "Yes"
    # api_key: optional SecretStr, default None       if set, protected endpoints require header X-API-Key
    # log_level: DEBUG|INFO|WARNING|ERROR, default INFO
    # prediction_log_path: optional Path, default None   if set, every prediction is appended as a JSON line
    pass
