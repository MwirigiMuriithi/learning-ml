"""Standardise names, aggregate to the modelling frequency, blank outliers, complete the time index,
and select series that are long and complete enough to model."""
from __future__ import annotations

import numpy as np
import pandas as pd

from bei.config import Config
from bei.timeutils import period_range, to_period_start

KEYS = ["market", "commodity", "price_type"]
PANEL_COLUMNS = ["period", *KEYS, "price", "n_obs", "is_imputed", "quality_flag"]


def canonical_commodity(raw: str, cfg: Config) -> str | None:
    name = raw.lower()
    for key, rule in cfg.commodities.items():
        if any(w in name for w in rule.include) and not any(w in name for w in rule.exclude):
            return key
    return None


def canonical_market(raw: str, cfg: Config) -> str:
    key = raw.strip().lower()
    return cfg.market_aliases.get(key, raw.strip().title())


def standardize(obs: pd.DataFrame, cfg: Config) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Map names, aggregate observations to one price per series and period (median)."""
    obs = obs[obs["price_type"].isin(cfg.price_types)].copy()
    raw_names = pd.Series(obs["commodity_raw"].unique())
    cmap = {r: canonical_commodity(r, cfg) for r in raw_names}
    mapping = (obs.assign(commodity=obs["commodity_raw"].map(cmap))
               .groupby(["commodity_raw", "commodity"], dropna=False).size().rename("rows").reset_index())
    obs["commodity"] = obs["commodity_raw"].map(cmap)
    obs = obs.dropna(subset=["commodity"])
    obs["market"] = obs["market_raw"].map({m: canonical_market(m, cfg) for m in obs["market_raw"].unique()})
    if cfg.markets:
        obs = obs[obs["market"].isin(cfg.markets)]
    obs = obs[obs["price_kes_kg"] > 0]
    obs["period"] = to_period_start(obs["date"], cfg.frequency)
    agg = (obs.groupby(["period", *KEYS])["price_kes_kg"]
           .agg(price="median", n_obs="size").reset_index())
    return agg, mapping


def _complete_and_clean(agg: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    full = period_range(agg["period"].min(), agg["period"].max(), cfg.frequency)
    out = []
    for key, g in agg.groupby(KEYS, sort=False):
        s = g.set_index("period")["price"].reindex(full)
        n = g.set_index("period")["n_obs"].reindex(full).fillna(0).astype(int)
        flag = pd.Series("", index=full, dtype=object)
        # blank outliers vs the local (centered) rolling median
        logp = np.log(s)
        med = logp.rolling(5, center=True, min_periods=3).median()
        bad = (logp - med).abs() > cfg.outlier_log_threshold
        s = s.mask(bad)
        flag[bad.fillna(False)] = "outlier"
        # limited forward fill
        filled = s.ffill(limit=cfg.fs.max_ffill)
        imputed = s.isna() & filled.notna()
        frame = pd.DataFrame({"period": full, "price": filled.to_numpy(), "n_obs": n.to_numpy(),
                              "is_imputed": imputed.to_numpy(), "quality_flag": flag.to_numpy()})
        for k, v in zip(KEYS, key):
            frame[k] = v
        out.append(frame)
    return pd.concat(out, ignore_index=True)[PANEL_COLUMNS]


def select_series(panel: pd.DataFrame, cfg: Config) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Keep series with enough history, completeness and recent reporting (rule in the blueprint, 4.7)."""
    fs, last_period = cfg.fs, panel["period"].max()
    rows, kept = [], []
    for key, g in panel.groupby(KEYS, sort=False):
        real = g[g["price"].notna() & ~g["is_imputed"]]
        if real.empty:
            continue
        first, last = real["period"].min(), real["period"].max()
        span = len(period_range(first, last, cfg.frequency))
        completeness = len(real) / max(span, 1)
        trailing_gap = len(period_range(last, last_period, cfg.frequency)) - 1
        ok = (span >= fs.min_series_periods and completeness >= cfg.min_completeness
              and trailing_gap <= fs.max_trailing_gap)
        rows.append({**dict(zip(KEYS, key)), "first": first, "last": last, "span_periods": span,
                     "completeness": round(completeness, 3), "trailing_gap": trailing_gap, "kept": ok})
        if ok:
            kept.append(g[g["period"] >= first])
    report = pd.DataFrame(rows)
    if not kept:
        raise ValueError("No series passed the selection rule. See the series report; relax min_series_periods / "
                         "min_completeness in configs/model.yaml or check commodity/market mapping in series.yaml.")
    return pd.concat(kept, ignore_index=True), report


def build_panel(obs: pd.DataFrame, cfg: Config) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    agg, mapping = standardize(obs, cfg)
    if agg.empty:
        raise ValueError("No observations left after mapping commodities/markets. Check configs/series.yaml.")
    panel, report = select_series(_complete_and_clean(agg, cfg), cfg)
    return panel, report, mapping
