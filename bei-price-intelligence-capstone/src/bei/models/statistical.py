"""Statistical models (Stage 6). Per-series fits are slow, so they are NOT in the automated global backtest.
Use this helper from a notebook or a dedicated script that fits each series once per fold cutoff."""
from __future__ import annotations

import numpy as np


def ets_logret_forecast(log_history: np.ndarray, horizon: int, season_period: int | None = None) -> float:
    """Damped-trend exponential smoothing on log prices; returns forecast log-return at `horizon`."""
    from statsmodels.tsa.holtwinters import ExponentialSmoothing

    y = np.asarray(log_history, float)
    seasonal = "add" if season_period and len(y) >= 2 * season_period else None
    fit = ExponentialSmoothing(y, trend="add", damped_trend=True, seasonal=seasonal,
                               seasonal_periods=season_period if seasonal else None).fit()
    return float(fit.forecast(horizon)[-1] - y[-1])
