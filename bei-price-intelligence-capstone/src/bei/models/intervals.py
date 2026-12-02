"""Split-conformal prediction intervals in log-return space (multiplicative, always positive in price space)."""
from __future__ import annotations

import numpy as np


def conformal_halfwidth(abs_resid: np.ndarray, alpha: float = 0.2) -> float:
    """Half-width for a (1 - alpha) interval from out-of-sample absolute residuals."""
    abs_resid = np.asarray(abs_resid, float)
    n = len(abs_resid)
    if n == 0:
        raise ValueError("no residuals to calibrate on")
    k = min(int(np.ceil((n + 1) * (1 - alpha))), n)
    return float(np.sort(abs_resid)[k - 1])


def price_interval(last_price: float, point_logret: float, halfwidth: float) -> tuple[float, float, float]:
    return (float(last_price * np.exp(point_logret - halfwidth)),
            float(last_price * np.exp(point_logret)),
            float(last_price * np.exp(point_logret + halfwidth)))
