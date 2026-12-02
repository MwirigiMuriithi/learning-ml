import numpy as np
import pandas as pd

from bei.evaluation.folds import rolling_origin_folds
from bei.evaluation.metrics import coverage, pinball, rmae, wape
from bei.models.intervals import conformal_halfwidth, price_interval
from bei.monitoring.drift import ks_drift, psi


def test_folds_never_train_on_future_labels():
    periods = pd.date_range("2015-01-01", periods=80, freq="MS")
    df = pd.DataFrame({"period": periods, "target_period": periods + pd.DateOffset(months=3)})
    n = 0
    for cut, tr, te in rolling_origin_folds(df, min_train_periods=36, step=3, test_periods=3):
        assert df.loc[tr, "target_period"].max() <= cut
        assert df.loc[te, "period"].min() > cut
        n += 1
    assert n > 5


def test_metrics():
    y, p, naive = np.array([10., 12., 14.]), np.array([10., 12., 15.]), np.array([9., 9., 9.])
    assert rmae(y, p, naive) < 1
    assert 0 <= wape(y, p) < 0.05
    assert pinball(y, y, 0.5) == 0
    assert coverage(y, y - 1, y + 1) == 1


def test_conformal_interval_coverage_and_order():
    rng = np.random.default_rng(0)
    resid = np.abs(rng.normal(0, 1, 500))
    hw = conformal_halfwidth(resid, 0.2)
    fresh = np.abs(rng.normal(0, 1, 5000))
    assert 0.75 < (fresh <= hw).mean() < 0.85
    lo, pt, hi = price_interval(100.0, 0.02, 0.1)
    assert 0 < lo < pt < hi


def test_psi_detects_shift_and_ignores_noise():
    rng = np.random.default_rng(1)
    ref = rng.normal(0, 1, 3000)
    assert psi(ref, rng.normal(0, 1, 600)) < 0.10
    assert psi(ref, rng.normal(1.0, 1, 600)) > 0.25
    assert ks_drift(ref, rng.normal(1.0, 1, 600))["drift"]
