"""Monitoring: prediction logging and drift detection (Lesson 5)."""
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

EPS = 1e-4  # avoids log(0) when a bin is empty

NUMERIC_FEATURES = ["tenure_months", "monthly_charges", "total_charges", "num_support_calls"]
CATEGORICAL_FEATURES = ["contract", "internet_service", "payment_method"]


# ------------------------------------------------------------------ prediction log
class PredictionLogger:
    """Append one JSON line per prediction:
    {"ts": <UTC ISO string>, "request_id": ..., "model_version": ..., "inputs": {...}, "probability": 0.81}
    Creating a NEW logger for an existing file must APPEND (never overwrite)."""

    def __init__(self, path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def log(self, request_id: str, model_version: str, inputs: dict, probability: float) -> None:
        record = {"ts": datetime.now(timezone.utc).isoformat(), "request_id": request_id,
                  "model_version": model_version, "inputs": inputs, "probability": float(probability)}
        with open(self.path, "a") as f:
            f.write(json.dumps(record) + "\n")


def read_prediction_log(path) -> pd.DataFrame:
    """One row per prediction; the `inputs` fields are flattened into columns."""
    with open(path) as f:
        records = [json.loads(line) for line in f if line.strip()]
    return pd.json_normalize(records).rename(columns=lambda c: c.replace("inputs.", ""))


# ------------------------------------------------------------------ drift metrics
def _psi(ref_p: np.ndarray, cur_p: np.ndarray) -> float:
    ref_p, cur_p = np.clip(ref_p, EPS, None), np.clip(cur_p, EPS, None)
    return float(np.sum((cur_p - ref_p) * np.log(cur_p / ref_p)))


def psi_numeric(ref, cur, bins: int = 10) -> float:
    """Population Stability Index for a numeric feature.

    1. drop NaNs from both samples
    2. bin edges = quantiles of the REFERENCE (np.quantile with np.linspace(0, 1, bins + 1)), duplicates removed (np.unique)
    3. make the first/last edge -inf/+inf so values outside the reference range are still counted
    4. proportions per bin for ref and cur (np.histogram) -> _psi(ref_p, cur_p)
    """
    ref = pd.Series(ref).dropna().to_numpy(float)
    cur = pd.Series(cur).dropna().to_numpy(float)
    edges = np.unique(np.quantile(ref, np.linspace(0, 1, bins + 1)))
    edges[0], edges[-1] = -np.inf, np.inf
    ref_p = np.histogram(ref, edges)[0] / len(ref)
    cur_p = np.histogram(cur, edges)[0] / len(cur)
    return _psi(ref_p, cur_p)


def psi_categorical(ref, cur) -> float:
    """PSI for a categorical feature: the 'bins' are the categories (union of both samples; a category that
    appears in only one sample has proportion 0 in the other). Drop NaNs first."""
    ref = pd.Series(ref).dropna().astype(str)
    cur = pd.Series(cur).dropna().astype(str)
    cats = sorted(set(ref) | set(cur))
    ref_p = ref.value_counts(normalize=True).reindex(cats, fill_value=0).to_numpy()
    cur_p = cur.value_counts(normalize=True).reindex(cats, fill_value=0).to_numpy()
    return _psi(ref_p, cur_p)


def psi_status(x: float) -> str:
    return "stable" if x < 0.10 else "moderate" if x < 0.25 else "major"


def drift_report(reference: pd.DataFrame, current: pd.DataFrame) -> pd.DataFrame:
    """One row per monitored feature, indexed by feature name, with columns: type, psi, status.
    Numeric features -> psi_numeric, categorical -> psi_categorical, status via psi_status."""
    rows = []
    for col in NUMERIC_FEATURES:
        p = psi_numeric(reference[col], current[col])
        rows.append({"feature": col, "type": "numeric", "psi": p, "status": psi_status(p)})
    for col in CATEGORICAL_FEATURES:
        p = psi_categorical(reference[col], current[col])
        rows.append({"feature": col, "type": "categorical", "psi": p, "status": psi_status(p)})
    return pd.DataFrame(rows).set_index("feature")


def summarize_drift(report: pd.DataFrame) -> dict:
    return {
        "n_major": int((report["status"] == "major").sum()),
        "n_moderate": int((report["status"] == "moderate").sum()),
        "major_features": report.index[report["status"] == "major"].tolist(),
        "needs_attention": bool((report["status"] == "major").any()),
    }
