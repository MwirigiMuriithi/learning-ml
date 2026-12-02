"""Rolling-origin (expanding window) cross-validation for supervised frames with `period`/`target_period`."""
from __future__ import annotations

import pandas as pd


def rolling_origin_folds(df: pd.DataFrame, min_train_periods: int, step: int, test_periods: int):
    """Yield (cutoff, train_index, test_index).

    train: rows whose label is fully known by the cutoff (target_period <= cutoff)  -> no future labels
    test : origins in the next `test_periods` origins after the cutoff. Their features only use data up to
           their own origin; the model was fitted only on data known at the cutoff.
    """
    origins = pd.DatetimeIndex(sorted(df["period"].unique()))
    for pos in range(min_train_periods, len(origins), step):
        cut = origins[pos]
        test_origins = origins[pos + 1: pos + 1 + test_periods]
        train = df.index[df["target_period"] <= cut]
        test = df.index[df["period"].isin(test_origins)]
        if len(test) and len(train):
            yield cut, train, test
