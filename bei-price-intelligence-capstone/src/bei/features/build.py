"""Leakage-safe feature builder. A row is an ORIGIN period t; every feature uses data with timestamp <= t.
Target y = log(price[t+h]) - log(price[t]). Calendar features use the TARGET period (known in advance)."""
from __future__ import annotations

import numpy as np
import pandas as pd

from bei.config import Config
from bei.timeutils import add_periods, period_range, season_phase

KEYS = ["market", "commodity", "price_type"]
CAT_COLS = ["market", "commodity", "price_type"]
NON_FEATURES = {"period", "target_period", "y", "horizon", "base_naive", "base_seasonal_naive", "base_logprice",
                *KEYS}


def complete_index(panel: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    """Ensure every series has every period (NaN where missing)."""
    full = period_range(panel["period"].min(), panel["period"].max(), cfg.frequency)
    out = []
    for key, g in panel.groupby(KEYS, sort=False):
        g = g.set_index("period")["price"].reindex(full).rename_axis("period").reset_index()
        for k, v in zip(KEYS, key):
            g[k] = v
        out.append(g)
    return pd.concat(out, ignore_index=True)


def add_features(g: pd.DataFrame, horizon: int, cfg: Config) -> pd.DataFrame:
    fs = cfg.fs
    g = g.sort_values("period").copy()
    s = np.log(g["price"])
    for k in fs.lags:
        g[f"lag_{k}"] = s.shift(k)
    for w in fs.rolls:
        r = s.rolling(w, min_periods=int(np.ceil(0.75 * w)))
        g[f"roll_mean_{w}"] = r.mean() - s
        g[f"roll_std_{w}"] = r.std()
    g[f"mom_{fs.mom_period}"] = s - s.shift(fs.mom_period)
    g["gap_season"] = s - s.rolling(fs.season_period, min_periods=int(0.75 * fs.season_period)).mean()
    g["n_missing_recent"] = g["price"].isna().rolling(fs.season_period // 4 or 3, min_periods=1).sum()

    g["horizon"] = horizon
    g["target_period"] = add_periods(g["period"], horizon, cfg.frequency)
    phase, cycle = season_phase(g["target_period"], cfg.frequency)
    g["season_sin"] = np.sin(2 * np.pi * phase / cycle)
    g["season_cos"] = np.cos(2 * np.pi * phase / cycle)

    g["base_logprice"] = s
    g["base_naive"] = 0.0
    anchor = fs.season_period - horizon                    # price at t+h-S is observed iff S-h >= 0
    g["base_seasonal_naive"] = (s.shift(anchor) - s) if anchor >= 0 else np.nan
    g["y"] = s.shift(-horizon) - s
    return g.dropna(subset=["lag_0"])                       # an observed price is needed at the origin


def build_supervised(panel: pd.DataFrame, horizon: int, cfg: Config,
                     covariates: pd.DataFrame | None = None, covariate_lags: tuple[int, ...] = (1, 3)) -> pd.DataFrame:
    full = complete_index(panel, cfg)
    sup = pd.concat([add_features(g, horizon, cfg) for _, g in full.groupby(KEYS, sort=False)], ignore_index=True)
    if covariates is not None:
        sup = add_covariates(sup, covariates, covariate_lags, cfg)
    return sup


def add_covariates(sup: pd.DataFrame, cov: pd.DataFrame, lags: tuple[int, ...], cfg: Config) -> pd.DataFrame:
    """Join national-level covariates (columns: period, <name>...) with availability lags.
    A value observed in period p becomes usable from period p+lag, so no future value is ever joined."""
    for lag in lags:
        shifted = cov.copy()
        shifted["period"] = add_periods(shifted["period"], lag, cfg.frequency)
        shifted = shifted.rename(columns={c: f"{c}_lag{lag}" for c in cov.columns if c != "period"})
        sup = sup.merge(shifted, on="period", how="left")
    return sup


def feature_columns(df: pd.DataFrame) -> list[str]:
    """Numeric model inputs (everything that is not a key, target or bookkeeping column)."""
    return [c for c in df.columns if c not in NON_FEATURES and pd.api.types.is_numeric_dtype(df[c])]
