from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def _load_synth():
    spec = importlib.util.spec_from_file_location("make_synthetic", ROOT / "scripts" / "make_synthetic.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="session")
def cfg():
    from bei.config import load_config
    return load_config("M")


@pytest.fixture(scope="session")
def synthetic_csv(tmp_path_factory) -> Path:
    synth = _load_synth()
    df = synth.make(start="2014-01-01", end="2024-08-01", markets=["Nairobi", "Kisumu", "Nakuru"])
    hxl = pd.DataFrame([{c: f"#{c}" for c in df.columns}])
    p = tmp_path_factory.mktemp("raw") / "wfp.csv"
    pd.concat([hxl, df]).to_csv(p, index=False)
    return p


@pytest.fixture(scope="session")
def panel_path(synthetic_csv, cfg, tmp_path_factory) -> Path:
    from bei.data.build_panel import main
    d = tmp_path_factory.mktemp("proc")
    main(["--source", "wfp", "--input", str(synthetic_csv), "--out", str(d / "panel.parquet"),
          "--reports", str(d / "reports")])
    return d / "panel.parquet"


@pytest.fixture(scope="session")
def model_dir(panel_path, cfg, tmp_path_factory) -> Path:
    from bei.training.train import run
    root = tmp_path_factory.mktemp("models")
    return run(str(panel_path), str(root), str(root / "reports"), cfg)


@pytest.fixture()
def client(model_dir, tmp_path):
    from fastapi.testclient import TestClient

    from bei.config import Settings
    from bei.serving.api.main import create_app
    settings = Settings(model_dir=str(model_dir), log_dir=str(tmp_path / "logs"), api_key="secret")
    with TestClient(create_app(settings=settings)) as c:
        yield c
