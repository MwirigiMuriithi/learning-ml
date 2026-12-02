import numpy as np
import pandas as pd

from bei.config import load_config
from bei.features.build import KEYS, add_covariates, build_supervised


def _panel(cfg, n=140, seed=0):
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2012-01-01" if cfg.frequency == "M" else "2020-01-06", periods=n, freq=cfg.pandas_freq)
    rows = []
    for m in ["A", "B"]:
        p = 50 * np.exp(np.cumsum(rng.normal(0, 0.03, n)))
        d = pd.DataFrame({"period": idx, "price": p, "market": m, "commodity": "maize_white", "price_type": "retail"})
        rows.append(d.drop(d.sample(6, random_state=1).index))
    return pd.concat(rows, ignore_index=True)


def _feat_cols(df):
    return [c for c in df.columns if c.startswith(("lag_", "roll_", "mom_", "gap_", "n_missing"))]


def test_no_future_leakage_monthly_and_weekly():
    for freq in ("M", "W"):
        cfg = load_config(freq)
        panel = _panel(cfg)
        base = build_supervised(panel, cfg.fs.horizons[1], cfg)
        t = sorted(panel["period"].unique())[90]
        corrupted = panel.copy()
        corrupted.loc[corrupted["period"] > t, "price"] *= 3          # corrupt everything after t
        pert = build_supervised(corrupted, cfg.fs.horizons[1], cfg)
        a = base[base["period"] <= t].set_index(KEYS + ["period"])[_feat_cols(base)]
        b = pert[pert["period"] <= t].set_index(KEYS + ["period"])[_feat_cols(pert)]
        pd.testing.assert_frame_equal(a, b)


def test_target_and_seasonal_anchor_are_correct():
    cfg = load_config("M")
    panel = _panel(cfg)
    h = 3
    sup = build_supervised(panel, h, cfg).dropna(subset=["y", "base_seasonal_naive"])
    row = sup[(sup["market"] == "A")].iloc[40]
    p = panel[panel["market"] == "A"].set_index("period")["price"]
    t = row["period"]
    tgt = t + pd.DateOffset(months=h)
    assert np.isclose(row["y"], np.log(p[tgt]) - np.log(p[t]))
    anchor = t + pd.DateOffset(months=h - cfg.fs.season_period)
    assert np.isclose(row["base_seasonal_naive"], np.log(p[anchor]) - np.log(p[t]))


def test_covariates_are_only_available_after_their_lag():
    cfg = load_config("M")
    panel = _panel(cfg)
    sup = build_supervised(panel, 1, cfg)
    cov = pd.DataFrame({"period": pd.date_range("2012-01-01", periods=140, freq="MS")})
    cov["rain"] = np.arange(140, dtype=float)
    out = add_covariates(sup, cov, (2,), cfg)
    r = out.iloc[50]
    pos = int(cov.index[cov["period"] == r["period"]][0])
    assert r["rain_lag2"] == pos - 2          # value from two periods earlier, never a later one
