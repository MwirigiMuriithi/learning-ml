"""Global LSTM (Stage 7) is intentionally a stub in the starter.

Design (see docs/phase-9-10-blueprint.md, section 8.5): input window of 52 weeks / 24 months of log-price plus
covariates, per-series scaling, quantile (pinball) head at 0.1/0.5/0.9, early stopping on a validation block
AFTER the training block, fixed seeds. Train it as a challenger on the SAME folds as the other models and log
fold-level predictions in the same schema as bei.evaluation.backtest so `summarize` works unchanged.
"""


def train_lstm(*args, **kwargs):  # noqa: D401
    raise NotImplementedError("LSTM challenger is left for Stage 7; see module docstring.")
