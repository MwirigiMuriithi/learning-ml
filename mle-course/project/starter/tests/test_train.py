import json

import pandas as pd
import pytest

from churnguard.data import DataValidationError, RAW_FEATURES
from churnguard.pipeline import build_pipeline
from churnguard.store import ModelStore
from churnguard.train import ModelQualityError, train
from conftest import DATA


@pytest.mark.m1
def test_pipeline_structure():
    pipe = build_pipeline("logreg", 0)
    assert [name for name, _ in pipe.steps] == ["features", "prep", "model"]
    assert type(pipe.steps[-1][1]).__name__ == "LogisticRegression"
    assert type(build_pipeline("rf", 0).steps[-1][1]).__name__ == "RandomForestClassifier"
    with pytest.raises(ValueError):
        build_pipeline("nonsense", 0)


@pytest.mark.m1
def test_train_returns_summary_and_saves_version(trained_store):
    store_dir, result = trained_store
    assert set(result) >= {"name", "version", "metrics", "n_train"}
    assert result["version"] == "v1.0.0" and result["n_train"] == 4000
    assert ModelStore(store_dir).versions("churn") == ["v1.0.0"]


@pytest.mark.m1
def test_model_quality(trained_store):
    _, result = trained_store
    assert result["metrics"]["roc_auc"] > 0.78
    assert {"roc_auc", "log_loss", "brier", "accuracy"} <= set(result["metrics"])


@pytest.mark.m1
def test_metadata_is_complete(trained_store):
    store_dir, _ = trained_store
    meta = ModelStore(store_dir).metadata("churn", "v1.0.0")
    assert meta["features"] == RAW_FEATURES
    assert len(meta["sha256"]) == 64 and meta["n_training_rows"] == 4000
    assert meta["extra"]["model_type"] == "logreg" and meta["extra"]["seed"] == 42


@pytest.mark.m1
def test_saved_pipeline_accepts_raw_dataframe(trained_store):
    store_dir, _ = trained_store
    model, _ = ModelStore(store_dir).load("churn")
    raw = pd.read_csv(DATA).head(5)[RAW_FEATURES]
    probs = model.predict_proba(raw)[:, 1]
    assert probs.shape == (5,) and ((probs >= 0) & (probs <= 1)).all()


@pytest.mark.m1
def test_training_is_reproducible(tmp_path):
    a = train(DATA, tmp_path / "a", model="logreg", seed=7)
    b = train(DATA, tmp_path / "b", model="logreg", seed=7)
    assert a["metrics"] == b["metrics"]


@pytest.mark.m1
def test_quality_gate_blocks_bad_models(tmp_path):
    with pytest.raises(ModelQualityError):
        train(DATA, tmp_path / "s", min_auc=0.99)
    assert ModelStore(tmp_path / "s").versions("churn") == []       # nothing was registered


@pytest.mark.m1
def test_second_training_bumps_minor_version(tmp_path):
    train(DATA, tmp_path / "s")
    second = train(DATA, tmp_path / "s", model="rf", seed=1)
    assert second["version"] == "v1.1.0"


@pytest.mark.m1
def test_invalid_data_never_reaches_training(tmp_path):
    bad = pd.read_csv(DATA)
    bad.loc[:50, "contract"] = "Weekly"
    path = tmp_path / "bad.csv"
    bad.to_csv(path, index=False)
    with pytest.raises(DataValidationError):
        train(path, tmp_path / "s")


@pytest.mark.m5
def test_training_logs_to_mlflow(tmp_path, monkeypatch):
    mlflow = pytest.importorskip("mlflow")
    monkeypatch.chdir(tmp_path)                                   # keep ./mlruns out of your project folder
    uri = f"sqlite:///{(tmp_path / 'mlflow.db').as_posix()}"
    result = train(DATA, tmp_path / "s", model="logreg", seed=3, mlflow_tracking_uri=uri, mlflow_experiment="t")
    mlflow.set_tracking_uri(uri)
    runs = mlflow.search_runs(experiment_names=["t"])
    assert len(runs) == 1
    row = runs.iloc[0]
    assert row["params.model_type"] == "logreg" and row["params.seed"] == "3"
    assert abs(row["metrics.roc_auc"] - result["metrics"]["roc_auc"]) < 1e-6
    assert row["tags.model_version"] == result["version"]
    assert isinstance(row["tags.data_hash"], str) and len(row["tags.data_hash"]) >= 8


@pytest.mark.m5
def test_no_mlflow_when_uri_not_given(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    train(DATA, tmp_path / "s")
    assert not (tmp_path / "mlruns").exists() and not (tmp_path / "mlflow.db").exists()
