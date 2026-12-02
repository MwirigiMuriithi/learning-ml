"""Global scikit-learn models (one model across all series). Target: log-return over the horizon."""
from __future__ import annotations

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from bei.config import Config
from bei.features.build import CAT_COLS


def make_pipeline(kind: str, feature_cols: list[str], cfg: Config) -> Pipeline:
    if kind == "ridge":
        num = Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())])
        est = Ridge(alpha=cfg.models.get("ridge", {}).get("alpha", 10.0))
    elif kind == "hgb":
        num = "passthrough"                 # HistGradientBoosting handles NaN natively
        p = cfg.models.get("hgb", {})
        est = HistGradientBoostingRegressor(
            loss="absolute_error", max_iter=p.get("max_iter", 200), learning_rate=p.get("learning_rate", 0.05),
            max_depth=p.get("max_depth", 4), min_samples_leaf=p.get("min_samples_leaf", 20),
            early_stopping=False, random_state=cfg.seed)
    else:
        raise ValueError(f"unknown ML model {kind!r}")
    pre = ColumnTransformer([
        ("num", num, feature_cols),
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CAT_COLS),
    ])
    return Pipeline([("pre", pre), ("est", est)])
