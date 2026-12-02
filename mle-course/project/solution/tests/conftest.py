from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "telco_churn.csv"
STREAM = ROOT / "data" / "churn_production_stream.csv"


@pytest.fixture(scope="session")
def trained_store(tmp_path_factory):
    """Train ONE model for the whole test session (fast: logistic regression)."""
    from churnguard.train import train

    store = tmp_path_factory.mktemp("store")
    result = train(DATA, store, model="logreg", seed=42)
    return store, result


@pytest.fixture
def settings(trained_store, tmp_path):
    from churnguard.config import Settings

    store, _ = trained_store
    return Settings(store_dir=store, model_name="churn", model_version="current")


@pytest.fixture
def make_client(trained_store):
    """Factory: make_client(**settings_overrides) -> a TestClient with the model loaded."""
    from fastapi.testclient import TestClient

    from churnguard.api import create_app
    from churnguard.config import Settings

    clients = []

    def _make(raise_server_exceptions=True, **overrides):
        store, _ = trained_store
        cfg = Settings(store_dir=overrides.pop("store_dir", store), **overrides)
        c = TestClient(create_app(cfg), raise_server_exceptions=raise_server_exceptions)
        c.__enter__()                      # run lifespan (loads the model)
        clients.append(c)
        return c

    yield _make
    for c in clients:
        c.__exit__(None, None, None)


RISKY = {
    "senior_citizen": 0, "partner": "No", "dependents": "No", "tenure_months": 2,
    "contract": "Month-to-month", "internet_service": "Fiber optic", "payment_method": "Electronic check",
    "paperless_billing": "Yes", "monthly_charges": 95.0, "total_charges": 190.0, "num_support_calls": 6,
}
SAFE = {
    "senior_citizen": 0, "partner": "Yes", "dependents": "Yes", "tenure_months": 60,
    "contract": "Two year", "internet_service": "DSL", "payment_method": "Credit card",
    "paperless_billing": "No", "monthly_charges": 50.0, "total_charges": 3000.0, "num_support_calls": 0,
}
