"""Loads and validates a model artifact directory (model.joblib + metadata.json + history.parquet)."""
from __future__ import annotations

import hashlib
import json
import logging
from pathlib import Path

import joblib
import pandas as pd
import sklearn

from bei.config import Config

log = logging.getLogger("bei.registry")


class ModelRegistry:
    def __init__(self, model_dir: Path, meta: dict, bundle: dict, history: pd.DataFrame):
        self.model_dir, self.meta, self.bundle, self.history = model_dir, meta, bundle, history
        self.cfg = Config(**meta["config"])
        self.version = meta["version"]
        self.name = meta["model_name"]
        self.horizons: list[int] = meta["horizons"]
        self.supported = {(s["market"], s["commodity"], s["price_type"]) for s in meta["supported_series"]}

    @classmethod
    def load(cls, model_dir: str | Path) -> ModelRegistry:
        d = Path(model_dir)
        meta_path = d / "metadata.json"
        if not meta_path.exists():
            raise FileNotFoundError(f"No model artifact at {d}. Train one first: make train")
        meta = json.loads(meta_path.read_text())
        digest = hashlib.sha256((d / "model.joblib").read_bytes()).hexdigest()
        if digest != meta["model_sha256"]:      # joblib/pickle can execute code: never load a tampered file
            raise RuntimeError("model.joblib hash does not match metadata.json; refusing to load")
        if meta["libraries"]["scikit-learn"] != sklearn.__version__:
            log.warning("artifact trained with scikit-learn %s but %s is installed",
                        meta["libraries"]["scikit-learn"], sklearn.__version__)
        bundle = joblib.load(d / "model.joblib")
        history = pd.read_parquet(d / "history.parquet")
        return cls(d, meta, bundle, history)

    def examples(self, n: int = 5) -> list[dict]:
        return [dict(zip(("market", "commodity", "price_type"), s)) for s in sorted(self.supported)[:n]]
