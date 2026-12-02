import json

import pandas as pd
import pytest

from bei.config import load_config
from bei.serving.registry import ModelRegistry
from bei.training.train import select_champion


def test_artifact_contents(model_dir):
    meta = json.loads((model_dir / "metadata.json").read_text())
    for k in ("version", "git_sha", "data_hash", "model_sha256", "feature_columns", "interval_halfwidth_log",
              "supported_series", "backtest", "locked_test", "libraries", "config"):
        assert k in meta, k
    assert (model_dir / "model.joblib").exists() and (model_dir / "history.parquet").exists()
    for h in meta["horizons"]:
        hw = meta["interval_halfwidth_log"][str(h)]
        assert hw["95"] >= hw["80"] > 0


def test_registry_refuses_tampered_model(model_dir, tmp_path):
    import shutil
    d = tmp_path / "tampered"
    shutil.copytree(model_dir, d)
    with open(d / "model.joblib", "ab") as f:
        f.write(b"x")
    with pytest.raises(RuntimeError, match="hash"):
        ModelRegistry.load(d)


def test_selection_rule_prefers_baseline_unless_clearly_beaten():
    cfg = load_config("M")
    h = cfg.fs.main_horizon

    def table(ridge):
        return pd.DataFrame({"model": ["naive", "seasonal_naive", "ridge", "hgb"], "horizon": h,
                             "rmae": [1.0, 0.9, ridge, 0.95]})
    assert select_champion(table(0.80), cfg)[0] == "ridge"          # beats 0.9 by > 3%
    assert select_champion(table(0.89), cfg)[0] == "seasonal_naive"   # only ~1% better: keep the baseline
