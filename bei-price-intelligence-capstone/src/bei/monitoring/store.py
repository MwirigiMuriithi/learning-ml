"""Append-only JSONL logs for predictions and observed (actual) prices. Single-process, starter-grade;
replace with Postgres tables when you outgrow it (the record schema stays the same)."""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd


def _path(log_dir: str, name: str) -> Path:
    p = Path(log_dir)
    p.mkdir(parents=True, exist_ok=True)
    return p / f"{name}.jsonl"


def append(log_dir: str, name: str, records: list[dict]) -> None:
    with open(_path(log_dir, name), "a", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, default=str) + "\n")


def read(log_dir: str, name: str) -> pd.DataFrame:
    p = _path(log_dir, name)
    if not p.exists() or p.stat().st_size == 0:
        return pd.DataFrame()
    return pd.read_json(p, lines=True, convert_dates=False)
