"""CLI: weekly monitoring report (drift + live performance) as JSON.

    python -m bei.monitoring.report --model-dir models/champion --log-dir logs --out reports/monitoring.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from bei.config import load_config
from bei.monitoring import store
from bei.monitoring.drift import drift_report
from bei.monitoring.performance import rolling_performance


def build_report(model_dir: str, log_dir: str) -> dict:
    mon = load_config().monitoring
    history = pd.read_parquet(Path(model_dir) / "history.parquet")
    meta = json.loads((Path(model_dir) / "metadata.json").read_text())
    return {
        "model_version": meta["version"],
        "drift": drift_report(history, mon.get("recent_periods", 12), mon.get("psi_warn", 0.10), mon.get("psi_alert", 0.25)),
        "performance": rolling_performance(store.read(log_dir, "predictions"), store.read(log_dir, "observations"),
                                           min_pairs=mon.get("perf_min_pairs", 20), rmae_alert=mon.get("rmae_alert", 1.0),
                                           coverage_low=mon.get("coverage_low", 0.65), coverage_high=mon.get("coverage_high", 0.95)),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", default="models/champion")
    ap.add_argument("--log-dir", default="logs")
    ap.add_argument("--out", default="reports/monitoring.json")
    a = ap.parse_args()
    rep = build_report(a.model_dir, a.log_dir)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(rep, indent=2))
    print(json.dumps({"drift": rep["drift"]["overall"], "performance": rep["performance"].get("status", "n/a")}))


if __name__ == "__main__":
    main()
