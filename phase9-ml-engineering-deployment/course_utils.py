"""
course_utils.py - helper module for Phase 9: Machine Learning Engineering & Deployment.

Provides:
  - load("filename.csv") -> loads DataFrame from data/ directory
  - setup(seed=42)       -> consistent plot styling, reproducible random state
  - check("label", fn)   -> friendly self-check for notebook practice exercises
  - calculate_psi(...)   -> Population Stability Index for data drift
  - calculate_ks(...)    -> Kolmogorov-Smirnov 2-sample test for drift
"""
from __future__ import annotations

import json
import os
import pathlib
import random
import warnings
from typing import Any, Callable, Dict, List, Tuple

import numpy as np
import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parent
DATA = ROOT / "data"

# Consistent palette across the machine learning curriculum
BLUE, ORANGE, GREEN, RED, PURPLE, GREY = (
    "#2b6cb0", "#dd6b20", "#2f855a", "#c53030", "#6b46c1", "#718096"
)
PALETTE = [BLUE, ORANGE, GREEN, RED, PURPLE, GREY]


def load(name: str) -> pd.DataFrame:
    """Load a dataset from the data/ directory, e.g. load('nairobi_maize_weekly.csv')."""
    target = DATA / name
    if not target.exists():
        raise FileNotFoundError(f"Dataset '{name}' not found in {DATA}. Run generate_data.py first.")
    if target.suffix == ".csv":
        return pd.read_csv(target)
    elif target.suffix == ".parquet":
        return pd.read_parquet(target)
    elif target.suffix == ".json":
        return pd.read_json(target)
    raise ValueError(f"Unsupported file format: {target.suffix}")


def setup(seed: int = 42) -> int:
    """Configure reproducible random seeds and consistent matplotlib styling."""
    warnings.filterwarnings("ignore")
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)

    try:
        import matplotlib.pyplot as plt
        plt.rcParams.update({
            "figure.figsize": (7.5, 4.5),
            "figure.dpi": 100,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.titlesize": 12,
            "axes.titleweight": "bold",
            "axes.labelsize": 11,
            "axes.prop_cycle": plt.cycler(color=PALETTE),
            "legend.frameon": False,
        })
    except ImportError:
        pass
    return seed


def check(label: str, test: Callable[[], Any]) -> bool:
    """
    Self-check function for notebook exercises.
    Passes a lambda so unsolved variables do not raise an unhandled NameError.
    """
    try:
        result = test()
        ok = bool(result)
    except Exception as e:
        ok = False
    status = "✅ PASSED   " if ok else "⏳ NOT YET  "
    print(f"{status}{label}")
    return ok


# =============================================================================
# Production & MLOps Helper Utilities
# =============================================================================

def calculate_psi(
    expected: np.ndarray | pd.Series | List[float],
    actual: np.ndarray | pd.Series | List[float],
    num_buckets: int = 10,
    epsilon: float = 1e-4
) -> float:
    """
    Calculate the Population Stability Index (PSI) between a baseline (expected)
    and a production/monitoring (actual) distribution.

    Interpretation:
      PSI < 0.10: Insignificant drift (stable)
      0.10 <= PSI < 0.20: Moderate drift (monitor closely)
      PSI >= 0.20: Significant drift (action/retraining required)
    """
    expected = np.asarray(expected, dtype=float)
    actual = np.asarray(actual, dtype=float)

    # Filter out NaNs
    expected = expected[~np.isnan(expected)]
    actual = actual[~np.isnan(actual)]

    if len(expected) == 0 or len(actual) == 0:
        return 0.0

    # Determine quantile bins based on the expected (baseline) distribution
    percentiles = np.linspace(0, 100, num_buckets + 1)
    bins = np.percentile(expected, percentiles)
    bins[0] = -np.inf
    bins[-1] = np.inf

    # Bucket counts
    expected_counts, _ = np.histogram(expected, bins=bins)
    actual_counts, _ = np.histogram(actual, bins=bins)

    # Proportions
    expected_pct = expected_counts / len(expected)
    actual_pct = actual_counts / len(actual)

    # Apply epsilon smoothing to prevent div by zero and log of zero
    expected_pct = np.clip(expected_pct, epsilon, 1.0)
    actual_pct = np.clip(actual_pct, epsilon, 1.0)

    # Normalize back to 1
    expected_pct /= expected_pct.sum()
    actual_pct /= actual_pct.sum()

    # PSI Formula: sum((actual - expected) * ln(actual / expected))
    psi_value = np.sum((actual_pct - expected_pct) * np.log(actual_pct / expected_pct))
    return float(psi_value)


def calculate_ks(
    reference: np.ndarray | pd.Series | List[float],
    current: np.ndarray | pd.Series | List[float]
) -> Tuple[float, float]:
    """
    Compute two-sample Kolmogorov-Smirnov test statistic and p-value.
    A p-value < 0.05 indicates statistically significant distribution shift.
    """
    from scipy import stats
    ref = np.asarray(reference, dtype=float)
    cur = np.asarray(current, dtype=float)
    ref = ref[~np.isnan(ref)]
    cur = cur[~np.isnan(cur)]
    res = stats.ks_2samp(ref, cur)
    return float(res.statistic), float(res.pvalue)


def generate_prediction_intervals(
    point_forecast: float | np.ndarray,
    residual_std: float,
    coverage: float = 0.80
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Compute calibrated prediction intervals for point forecasts.
    z_score for 80% is ~1.282, 95% is ~1.960.
    """
    z_map = {0.80: 1.28155, 0.90: 1.64485, 0.95: 1.95996}
    z = z_map.get(coverage, 1.28155)
    margin = z * residual_std
    y = np.asarray(point_forecast)
    return np.maximum(0.0, y - margin), y + margin
