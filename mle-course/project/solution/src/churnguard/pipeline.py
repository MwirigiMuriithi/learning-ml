"""Assemble preprocessing + model into ONE object (Lessons 1 & 3)."""
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from .data import RAW_CATEGORICAL, RAW_NUMERIC
from .features import ENGINEERED, FeatureEngineer


def make_estimator(name: str, seed: int):
    if name == "logreg":
        return LogisticRegression(max_iter=1000)
    if name == "rf":
        return RandomForestClassifier(n_estimators=200, min_samples_leaf=5, random_state=seed, n_jobs=1)
    if name == "gbm":
        return HistGradientBoostingClassifier(random_state=seed)
    raise ValueError(f"unknown model '{name}' (choose logreg, rf or gbm)")


def build_pipeline(model: str = "logreg", seed: int = 0) -> Pipeline:
    """Return an UNFITTED sklearn Pipeline with exactly three named steps:

        "features" -> FeatureEngineer()
        "prep"     -> ColumnTransformer: numeric (RAW_NUMERIC + ENGINEERED): median-impute then StandardScaler;
                                         categorical (RAW_CATEGORICAL): most-frequent-impute then OneHotEncoder(handle_unknown="ignore")
        "model"    -> make_estimator(model, seed)
    """
    numeric = RAW_NUMERIC + ENGINEERED
    prep = ColumnTransformer([
        ("num", Pipeline([("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler())]), numeric),
        ("cat", Pipeline([("impute", SimpleImputer(strategy="most_frequent")),
                          ("onehot", OneHotEncoder(handle_unknown="ignore"))]), RAW_CATEGORICAL),
    ])
    return Pipeline([("features", FeatureEngineer()), ("prep", prep), ("model", make_estimator(model, seed))])
