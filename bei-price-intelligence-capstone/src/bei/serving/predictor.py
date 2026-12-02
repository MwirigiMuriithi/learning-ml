"""Inference pipeline: history -> leakage-safe features at the last observed period -> forecasts + intervals."""
from __future__ import annotations

import numpy as np
import pandas as pd

from bei.features.build import KEYS, add_features, complete_index
from bei.models.intervals import price_interval
from bei.serving.registry import ModelRegistry
from bei.timeutils import add_periods, to_period_start


class InputError(ValueError):
    """Raised for client-fixable problems (mapped to HTTP 422)."""


def forecast_series(reg: ModelRegistry, market: str, commodity: str, price_type: str,
                    periods: list, prices: list[float], horizons: list[int]) -> dict:
    cfg = reg.cfg
    if (market, commodity, price_type) not in reg.supported:
        raise InputError("unsupported_series")
    bad = [h for h in horizons if h not in reg.horizons]
    if bad:
        raise InputError(f"unsupported horizons {bad}; supported: {reg.horizons}")

    df = pd.DataFrame({"period": to_period_start(pd.Series(pd.to_datetime(periods)), cfg.frequency), "price": prices})
    if df["period"].duplicated().any():
        raise InputError(f"two observations fall in the same {'month' if cfg.frequency == 'M' else 'week'}")
    df = df.sort_values("period")
    if len(df) < cfg.fs.season_period:
        raise InputError(f"need at least {cfg.fs.season_period} periods of history, got {len(df)}")
    for k, v in zip(KEYS, (market, commodity, price_type)):
        df[k] = v
    panel = complete_index(df, cfg)
    last = panel["period"].max()
    if panel.loc[panel["period"] == last, "price"].isna().any():
        raise InputError("the most recent period has no price")

    warnings: list[str] = []
    gaps = int(panel["price"].isna().sum())
    if gaps:
        warnings.append(f"{gaps} missing period(s) in the supplied history; features use available data")

    bundle = reg.bundle
    feats, cats = bundle["feature_cols"], bundle["cat_cols"]
    last_price = float(panel.loc[panel["period"] == last, "price"].iloc[0])
    levels = sorted(next(iter(reg.meta["interval_halfwidth_log"].values())).keys(), key=int)
    out = []
    for h in horizons:
        feat = add_features(panel, h, cfg)
        row = feat[feat["period"] == last].copy()
        for c in feats:                                   # covariate columns absent in stateless mode -> NaN
            if c not in row:
                row[c] = np.nan
        comps = bundle["pipelines"][h]
        if comps:
            r = float(np.mean([p.predict(row[feats + cats])[0] for p in comps.values()]))
        elif bundle["kind"] == "seasonal_naive":
            r = float(row["base_seasonal_naive"].fillna(0.0).iloc[0])
        else:
            r = 0.0
        hw = reg.meta["interval_halfwidth_log"][str(h)]
        entry = {"horizon": h, "target_period": add_periods(last, h, cfg.frequency).date()}
        _, point, _ = price_interval(last_price, r, 0.0)
        entry["point"] = point
        for lv in levels:
            lo, _, hi = price_interval(last_price, r, hw[lv])
            entry[f"lower_{lv}"], entry[f"upper_{lv}"] = lo, hi
        out.append(entry)
    if reg.meta["kind"] in ("naive", "seasonal_naive"):
        warnings.append("champion is a baseline model: no ML candidate beat it in backtesting")
    return {"as_of": last.date(), "last_price": last_price, "forecasts": out, "warnings": warnings}
