"""Baselines predict the log-return directly from columns built by the feature builder."""
from __future__ import annotations

import numpy as np
import pandas as pd

BASELINES = ("naive", "seasonal_naive")


def predict_baseline(kind: str, df: pd.DataFrame) -> np.ndarray:
    if kind == "naive":
        return np.zeros(len(df))
    if kind == "seasonal_naive":      # price one season before the target; falls back to naive if unavailable
        return df["base_seasonal_naive"].fillna(0.0).to_numpy()
    raise ValueError(f"unknown baseline {kind!r}")
