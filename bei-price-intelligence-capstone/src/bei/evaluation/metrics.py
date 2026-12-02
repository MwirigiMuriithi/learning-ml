from __future__ import annotations

import numpy as np
import pandas as pd

ROW_KEYS = ["horizon", "cutoff", "period", "market", "commodity", "price_type"]


def wape(y, p) -> float:
    y, p = np.asarray(y, float), np.asarray(p, float)
    return float(np.abs(y - p).sum() / np.abs(y).sum())


def rmae(y, p, naive) -> float:
    """MAE of the model divided by MAE of the naive forecast on the same rows. Below 1 beats naive."""
    y, p, naive = (np.asarray(a, float) for a in (y, p, naive))
    return float(np.abs(y - p).mean() / np.abs(y - naive).mean())


def pinball(y, q, tau: float) -> float:
    d = np.asarray(y, float) - np.asarray(q, float)
    return float(np.mean(np.maximum(tau * d, (tau - 1) * d)))


def coverage(y, lo, hi) -> float:
    y, lo, hi = (np.asarray(a, float) for a in (y, lo, hi))
    return float(np.mean((y >= lo) & (y <= hi)))


def directional_accuracy(actual_change, predicted_change) -> float:
    a, p = np.sign(np.asarray(actual_change, float)), np.sign(np.asarray(predicted_change, float))
    return float(np.mean(a == p))


def with_price_errors(preds: pd.DataFrame) -> pd.DataFrame:
    """Add price-scale columns (KES/kg) to log-return predictions."""
    d = preds.copy()
    d["actual"] = np.exp(d["base_logprice"] + d["y_true"])
    d["forecast"] = np.exp(d["base_logprice"] + d["y_pred"])
    d["abs_err"] = (d["actual"] - d["forecast"]).abs()
    return d


def summarize(preds: pd.DataFrame, by: list[str] | None = None, baseline: str = "naive") -> pd.DataFrame:
    """Per model and horizon: n, MAE, WAPE, rMAE vs the naive baseline on identical rows."""
    d = with_price_errors(preds)
    naive = d[d["model"] == baseline][ROW_KEYS + ["abs_err"]].rename(columns={"abs_err": "naive_abs_err"})
    d = d.merge(naive, on=ROW_KEYS, how="left")
    group = ["model", "horizon", *(by or [])]
    out = (d.groupby(group)
           .apply(lambda g: pd.Series({
               "n": len(g), "mae": g["abs_err"].mean(), "wape": g["abs_err"].sum() / g["actual"].sum(),
               "rmae": g["abs_err"].mean() / g["naive_abs_err"].mean() if g["naive_abs_err"].notna().all() else np.nan,
               "bias": (g["forecast"] - g["actual"]).mean()}), include_groups=False)
           .reset_index())
    return out
