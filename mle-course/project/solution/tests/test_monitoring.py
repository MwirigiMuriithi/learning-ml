import numpy as np
import pandas as pd
import pytest

from churnguard.monitoring import (PredictionLogger, drift_report, psi_categorical, psi_numeric,
                                   read_prediction_log, summarize_drift)
from conftest import DATA, RISKY, SAFE, STREAM

pytestmark = pytest.mark.m6


@pytest.fixture(scope="module")
def reference():
    return pd.read_csv(DATA)


@pytest.fixture(scope="module")
def stream():
    return pd.read_csv(STREAM)


def test_psi_numeric_identical_is_zero():
    x = np.random.default_rng(0).normal(size=2000)
    assert psi_numeric(x, x) < 1e-6


def test_psi_numeric_detects_a_shift():
    rng = np.random.default_rng(1)
    ref, same, shifted = rng.normal(0, 1, 5000), rng.normal(0, 1, 5000), rng.normal(1.5, 1, 5000)
    assert psi_numeric(ref, same) < 0.05
    assert psi_numeric(ref, shifted) > 0.25


def test_psi_numeric_handles_nan_and_out_of_range_values():
    ref = np.r_[np.arange(100, dtype=float), np.nan]
    cur = np.r_[np.arange(500, 600, dtype=float), np.nan, np.nan]         # entirely outside the reference range
    assert psi_numeric(ref, cur) > 0.25


def test_psi_categorical():
    ref = ["a"] * 70 + ["b"] * 30
    assert psi_categorical(ref, ref) < 1e-6
    assert psi_categorical(ref, ["a"] * 30 + ["b"] * 70) > 0.25
    assert psi_categorical(ref, ref + ["NEW"] * 40) > 0.1                 # a never-seen category
    assert psi_categorical(ref + [None], ref) < 1e-6                      # NaN ignored


def test_drift_report_is_quiet_before_the_change(reference, stream):
    report = drift_report(reference, stream[stream.week == 3])
    assert list(report.columns) == ["type", "psi", "status"]
    assert set(report.index) >= {"tenure_months", "monthly_charges", "internet_service", "contract"}
    assert not summarize_drift(report)["needs_attention"]


def test_drift_report_catches_the_change(reference, stream):
    summary = summarize_drift(drift_report(reference, stream[stream.week == 11]))
    assert summary["needs_attention"] and summary["n_major"] >= 3
    assert {"monthly_charges", "internet_service"} <= set(summary["major_features"])


def test_prediction_logger_appends_json_lines(tmp_path):
    path = tmp_path / "logs" / "p.jsonl"                                  # parent folder doesn't exist yet
    PredictionLogger(path).log("r1", "v1.0.0", {"tenure_months": 3}, 0.8)
    PredictionLogger(path).log("r2", "v1.0.0", {"tenure_months": 9}, 0.2)   # NEW logger, same file -> append
    df = read_prediction_log(path)
    assert df["request_id"].tolist() == ["r1", "r2"] and df["tenure_months"].tolist() == [3, 9]
    assert pd.to_datetime(df["ts"], utc=True).notna().all()


def test_api_logs_every_prediction(make_client, tmp_path):
    path = tmp_path / "preds.jsonl"
    c = make_client(prediction_log_path=path)
    c.post("/predict", json=RISKY)
    c.post("/predict/batch", json={"customers": [SAFE, SAFE]})
    c.post("/predict", json={**RISKY, "contract": "Weekly"})               # invalid -> must NOT be logged
    df = read_prediction_log(path)
    assert len(df) == 3 and df["model_version"].eq("v1.0.0").all()
    assert df["contract"].tolist() == ["Month-to-month", "Two year", "Two year"]


def test_api_does_not_log_when_not_configured(make_client, tmp_path):
    make_client().post("/predict", json=RISKY)
    assert not list(tmp_path.glob("*.jsonl"))


def test_drift_script_exit_codes(reference):
    import subprocess, sys
    from conftest import ROOT
    base = [sys.executable, str(ROOT / "scripts" / "drift_report.py"), "--reference", str(DATA), "--current", str(STREAM)]
    assert subprocess.run(base + ["--week", "3"], capture_output=True).returncode == 0
    assert subprocess.run(base + ["--week", "11"], capture_output=True).returncode == 1
