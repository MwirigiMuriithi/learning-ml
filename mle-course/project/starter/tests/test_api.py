import json

import pytest

from conftest import RISKY, SAFE

pytestmark = pytest.mark.m2


def test_health_ok(make_client):
    r = make_client().get("/health")
    assert r.status_code == 200
    assert r.json() == {"status": "ok", "model_loaded": True, "model_version": "v1.0.0"}


def test_health_is_503_when_the_model_cannot_be_loaded(make_client, tmp_path):
    c = make_client(store_dir=tmp_path / "empty")
    assert c.get("/health").status_code == 503
    assert c.get("/health").json()["model_loaded"] is False
    assert c.post("/predict", json=RISKY).status_code == 503


def test_model_info(make_client):
    body = make_client().get("/model/info").json()
    assert body["name"] == "churn" and body["version"] == "v1.0.0"
    assert len(body["features"]) == 11 and "roc_auc" in body["metrics"] and "created_at" in body


def test_predict_contract(make_client):
    r = make_client().post("/predict", json=RISKY)
    assert r.status_code == 200
    body = r.json()
    assert set(body) == {"churn_probability", "churn_prediction", "risk_band", "threshold", "model_name", "model_version"}
    assert 0 <= body["churn_probability"] <= 1 and body["model_version"] == "v1.0.0"
    assert body["risk_band"] in {"low", "medium", "high"}


def test_every_response_carries_a_request_id(make_client):
    c = make_client()
    assert c.post("/predict", json=RISKY).headers["x-request-id"]
    assert c.get("/health", headers={"X-Request-ID": "abc123"}).headers["x-request-id"] == "abc123"


def test_risky_customer_scores_clearly_higher(make_client):
    c = make_client()
    p_risky = c.post("/predict", json=RISKY).json()["churn_probability"]
    p_safe = c.post("/predict", json=SAFE).json()["churn_probability"]
    assert p_risky > p_safe + 0.2


def test_missing_optional_money_fields_are_fine(make_client):
    c = make_client()
    body = {k: v for k, v in RISKY.items() if k not in ("total_charges", "monthly_charges")}
    assert c.post("/predict", json=body).status_code == 200


def test_threshold_setting_changes_the_label(make_client):
    assert make_client(threshold=0.0).post("/predict", json=SAFE).json()["churn_prediction"] == "Yes"
    assert make_client(threshold=1.0).post("/predict", json=RISKY).json()["churn_prediction"] == "No"


def test_batch_preserves_order(make_client):
    r = make_client().post("/predict/batch", json={"customers": [RISKY, SAFE, RISKY]})
    assert r.status_code == 200
    probs = [p["churn_probability"] for p in r.json()["predictions"]]
    assert r.json()["count"] == 3 and probs[0] == probs[2] > probs[1]


def test_batch_limits(make_client):
    c = make_client()
    assert c.post("/predict/batch", json={"customers": []}).status_code == 422
    assert c.post("/predict/batch", json={"customers": [RISKY] * 501}).status_code == 422
    assert c.post("/predict/batch", json={"customers": [RISKY] * 500}).status_code == 200


@pytest.mark.parametrize("field,value", [
    ("tenure_months", -1), ("tenure_months", "three"), ("contract", "Weekly"), ("monthly_charges", "free"),
    ("num_support_calls", 10_000), ("senior_citizen", 2), ("partner", "maybe"), ("internet_service", "5G"),
])
def test_invalid_values_get_a_422_envelope(make_client, field, value):
    r = make_client().post("/predict", json={**RISKY, field: value})
    assert r.status_code == 422
    assert r.json()["error"] == "validation_error"
    assert r.json()["details"][0]["field"] == field


def test_missing_and_extra_fields_are_rejected(make_client):
    c = make_client()
    missing = {k: v for k, v in RISKY.items() if k != "contract"}
    assert c.post("/predict", json=missing).status_code == 422
    assert c.post("/predict", json={**RISKY, "tenure_month": 3}).status_code == 422


def test_batch_error_names_the_offending_row(make_client):
    r = make_client().post("/predict/batch", json={"customers": [RISKY, {**RISKY, "contract": "Weekly"}]})
    assert r.status_code == 422 and r.json()["details"][0]["field"] == "customers.1.contract"


def test_malformed_json(make_client):
    r = make_client().post("/predict", content="{not json", headers={"Content-Type": "application/json"})
    assert r.status_code == 422 and r.json()["error"] == "validation_error"


def test_unknown_route_and_wrong_method_use_the_envelope(make_client):
    c = make_client()
    r = c.get("/nope")
    assert r.status_code == 404 and r.json()["error"] == "http_error"
    assert c.get("/predict").status_code == 405


def test_unexpected_errors_return_a_safe_500(make_client):
    c = make_client(raise_server_exceptions=False)

    def boom(*a, **k):
        raise RuntimeError("secret internal detail: /srv/models/xyz")

    c.app.state.model.predict_proba = boom
    r = c.post("/predict", json=RISKY)
    assert r.status_code == 500
    assert r.json() == {"error": "internal_error", "message": "Something went wrong on our side."}
    assert "secret" not in r.text


def test_api_key_protects_prediction_endpoints(make_client):
    c = make_client(api_key="s3cret")
    assert c.get("/health").status_code == 200                                   # health stays open
    assert c.post("/predict", json=RISKY).status_code == 401
    assert c.post("/predict", json=RISKY, headers={"X-API-Key": "wrong"}).status_code == 401
    assert c.get("/model/info").status_code == 401
    assert c.post("/predict/batch", json={"customers": [RISKY]}).status_code == 401
    ok = c.post("/predict", json=RISKY, headers={"X-API-Key": "s3cret"})
    assert ok.status_code == 200
    assert c.post("/predict", json=RISKY).json()["error"] == "http_error"


def test_no_api_key_configured_means_open(make_client):
    assert make_client().post("/predict", json=RISKY).status_code == 200


def test_settings_are_typed_and_validated():
    from pydantic import ValidationError

    from churnguard.config import Settings

    s = Settings()
    assert s.threshold == 0.5 and s.model_name == "churn" and s.api_key is None and s.prediction_log_path is None
    with pytest.raises(ValidationError):
        Settings(threshold=1.5)
    assert "s3cret" not in repr(Settings(api_key="s3cret"))


def test_settings_read_environment_variables(monkeypatch):
    from churnguard.config import Settings

    monkeypatch.setenv("CHURNGUARD_THRESHOLD", "0.7")
    monkeypatch.setenv("CHURNGUARD_MODEL_VERSION", "v1.2.0")
    s = Settings()
    assert s.threshold == 0.7 and s.model_version == "v1.2.0"
