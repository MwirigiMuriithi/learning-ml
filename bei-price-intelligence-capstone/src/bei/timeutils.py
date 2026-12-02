"""Frequency-agnostic period helpers. Frequency is "M" (month start) or "W" (Monday start)."""
from __future__ import annotations

import pandas as pd

PANDAS_FREQ = {"M": "MS", "W": "W-MON"}


def to_period_start(ts: pd.Series, freq: str) -> pd.Series:
    ts = pd.to_datetime(ts)
    if freq == "M":
        return ts.dt.to_period("M").dt.to_timestamp()
    if freq == "W":
        return ts.dt.normalize() - pd.to_timedelta(ts.dt.weekday, unit="D")
    raise ValueError(f"unknown frequency {freq!r}")


def add_periods(ts: pd.Series | pd.Timestamp, n: int, freq: str):
    """Shift period starts by n periods (n may be negative)."""
    if isinstance(ts, pd.Timestamp):
        return add_periods(pd.Series([ts]), n, freq).iloc[0]
    if freq == "M":
        return (pd.to_datetime(ts).dt.to_period("M") + n).dt.to_timestamp()
    if freq == "W":
        return pd.to_datetime(ts) + pd.Timedelta(weeks=n)
    raise ValueError(f"unknown frequency {freq!r}")


def period_range(start, end, freq: str) -> pd.DatetimeIndex:
    return pd.date_range(start, end, freq=PANDAS_FREQ[freq])


def season_phase(ts: pd.Series, freq: str) -> tuple[pd.Series, float]:
    """Position in the year and the cycle length used for sine/cosine terms."""
    if freq == "M":
        return pd.to_datetime(ts).dt.month.astype(float), 12.0
    return pd.to_datetime(ts).dt.isocalendar().week.astype(float), 52.18
