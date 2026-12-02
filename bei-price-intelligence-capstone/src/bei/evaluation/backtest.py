from __future__ import annotations

import pandas as pd

from bei.config import Config
from bei.evaluation.folds import rolling_origin_folds
from bei.features.build import CAT_COLS
from bei.models.baselines import BASELINES, predict_baseline
from bei.models.ml import make_pipeline

META = ["market", "commodity", "price_type", "period", "target_period", "base_logprice"]


def _rows(sup, idx, model, horizon, cutoff, pred):
    d = sup.loc[idx, META].copy()
    d["model"], d["horizon"], d["cutoff"] = model, horizon, cutoff
    d["y_true"], d["y_pred"] = sup.loc[idx, "y"].to_numpy(), pred
    return d


def run_backtest(sup: pd.DataFrame, feature_cols: list[str], cfg: Config, horizon: int,
                 ml_models: tuple[str, ...] = ("ridge", "hgb")) -> pd.DataFrame:
    """Same folds, same rows, for every model. Returns log-return predictions per fold."""
    fs, out = cfg.fs, []
    x_cols = feature_cols + CAT_COLS
    for cutoff, tr, te in rolling_origin_folds(sup, fs.min_train_periods, fs.step, fs.test_periods):
        for b in BASELINES:
            out.append(_rows(sup, te, b, horizon, cutoff, predict_baseline(b, sup.loc[te])))
        preds = {}
        for name in ml_models:
            pipe = make_pipeline(name, feature_cols, cfg)
            pipe.fit(sup.loc[tr, x_cols], sup.loc[tr, "y"])
            preds[name] = pipe.predict(sup.loc[te, x_cols])
            out.append(_rows(sup, te, name, horizon, cutoff, preds[name]))
        if len(ml_models) == 2:
            avg = sum(preds.values()) / len(preds)
            out.append(_rows(sup, te, "ridge_hgb_avg", horizon, cutoff, avg))
    if not out:
        raise ValueError("No backtest folds: not enough history for min_train_periods. Lower it in configs/model.yaml.")
    return pd.concat(out, ignore_index=True)


def run_locked(sup: pd.DataFrame, feature_cols: list[str], cfg: Config, horizon: int, locked_cut: pd.Timestamp,
               ml_models: tuple[str, ...] = ("ridge", "hgb")) -> pd.DataFrame:
    """One-shot evaluation on the locked final period: train on labels known by `locked_cut`,
    test on origins after it. Call this ONCE, after model selection."""
    x_cols = feature_cols + CAT_COLS
    tr = sup.index[sup["target_period"] <= locked_cut]
    te = sup.index[sup["period"] > locked_cut]
    if len(te) == 0:
        raise ValueError("Locked test period is empty; reduce locked_test_periods or add data.")
    out = [_rows(sup, te, b, horizon, locked_cut, predict_baseline(b, sup.loc[te])) for b in BASELINES]
    preds = {}
    for name in ml_models:
        pipe = make_pipeline(name, feature_cols, cfg)
        pipe.fit(sup.loc[tr, x_cols], sup.loc[tr, "y"])
        preds[name] = pipe.predict(sup.loc[te, x_cols])
        out.append(_rows(sup, te, name, horizon, locked_cut, preds[name]))
    if len(ml_models) == 2:
        out.append(_rows(sup, te, "ridge_hgb_avg", horizon, locked_cut, sum(preds.values()) / 2))
    return pd.concat(out, ignore_index=True)
