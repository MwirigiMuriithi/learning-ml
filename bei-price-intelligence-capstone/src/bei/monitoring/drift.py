"""Data-drift statistics (PSI, KS) and a per-commodity drift report on price log-returns."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats


def psi(expected: np.ndarray, actual: np.ndarray, bins: int = 10, eps: float = 1e-6) -> float:
    """Population Stability Index with quantile bins taken from the reference (expected) sample."""
    expected, actual = np.asarray(expected, float), np.asarray(actual, float)
    edges = np.unique(np.quantile(expected, np.linspace(0, 1, bins + 1)))
    edges[0], edges[-1] = -np.inf, np.inf
    e = np.histogram(expected, edges)[0] / len(expected)
    a = np.histogram(actual, edges)[0] / len(actual)
    e, a = np.clip(e, eps, None), np.clip(a, eps, None)
    return float(np.sum((a - e) * np.log(a / e)))


def ks_drift(expected: np.ndarray, actual: np.ndarray, alpha: float = 0.01) -> dict:
    stat, p = stats.ks_2samp(expected, actual)
    return {"ks_stat": float(stat), "p_value": float(p), "drift": bool(p < alpha)}


def status(value: float, warn: float, alert: float) -> str:
    return "alert" if value > alert else "warn" if value > warn else "ok"


def drift_report(history: pd.DataFrame, recent_periods: int = 12, psi_warn: float = 0.10,
                 psi_alert: float = 0.25) -> dict:
    """Compare the last `recent_periods` one-period log-returns with the earlier history, pooled by commodity,
    plus how far the recent mean log-price level sits from the reference (in reference std units)."""
    h = history.sort_values("period").copy()
    h["logp"] = np.log(h["price"])
    h["ret"] = h.groupby(["market", "commodity", "price_type"])["logp"].diff()
    cutoff = sorted(h["period"].unique())[-recent_periods]
    out = {"recent_from": str(pd.Timestamp(cutoff).date()), "commodities": {}}
    for commodity, g in h.dropna(subset=["ret"]).groupby("commodity"):
        ref, rec = g[g["period"] < cutoff]["ret"].to_numpy(), g[g["period"] >= cutoff]["ret"].to_numpy()
        if len(ref) < 50 or len(rec) < 10:
            out["commodities"][commodity] = {"status": "insufficient_data", "n_ref": len(ref), "n_recent": len(rec)}
            continue
        p = psi(ref, rec)
        lvl_ref = h[(h["commodity"] == commodity) & (h["period"] < cutoff)]["logp"]
        lvl_rec = h[(h["commodity"] == commodity) & (h["period"] >= cutoff)]["logp"]
        z = float((lvl_rec.mean() - lvl_ref.mean()) / (lvl_ref.std() or 1.0))
        out["commodities"][commodity] = {"psi_returns": round(p, 4), "status": status(p, psi_warn, psi_alert),
                                         "level_shift_z": round(z, 2), **ks_drift(ref, rec),
                                         "n_ref": len(ref), "n_recent": len(rec)}
    worst = [v["status"] for v in out["commodities"].values()]
    out["overall"] = "alert" if "alert" in worst else "warn" if "warn" in worst else "ok"
    return out
