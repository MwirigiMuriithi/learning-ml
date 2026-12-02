
SERIES = {"market": "Nairobi", "commodity": "maize_white", "price_type": "retail"}


def _history(client, n=24):
    pts = client.get("/v1/history", params=SERIES).json()["points"]
    return pts[-n:]


def test_health_and_meta(client):
    assert client.get("/health/live").json()["status"] == "alive"
    assert client.get("/health/ready").status_code == 200
    m = client.get("/v1/meta").json()
    assert m["frequency"] == "M" and m["n_series"] > 0
    assert client.get("/v1/series", params={"commodity": "tomatoes", "limit": 3}).json()["total"] > 0


def test_stateless_predict_returns_ordered_intervals(client):
    r = client.post("/v1/predict", json={**SERIES, "history": [{"period": p["period"], "price_kes_kg": p["price_kes_kg"]} for p in _history(client)],
                                          "horizons": [1, 3]})
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["model_version"] and body["naive_baseline"] > 0 and r.headers["x-request-id"]
    for f in body["forecasts"]:
        assert 0 < f["lower_95"] <= f["lower_80"] <= f["point"] <= f["upper_80"] <= f["upper_95"]


def test_stateful_forecast_defaults_to_all_horizons(client):
    r = client.post("/v1/forecast", json=SERIES)
    assert r.status_code == 200
    assert [f["horizon"] for f in r.json()["forecasts"]] == client.get("/v1/meta").json()["horizons"]


def test_validation_errors_are_422_with_a_clear_body(client):
    hist = _history(client)
    cases = [
        {**SERIES, "history": hist[:3]},                                        # too short
        {**SERIES, "history": [{"period": "2024-01-01", "price_kes_kg": -5}] * 12},   # negative price
        {**SERIES, "history": hist, "horizons": [0]},                           # bad horizon
        {**SERIES, "history": hist[::-1]},                                      # not oldest->newest
        {**SERIES, "history": hist, "horizons": [5]},                           # horizon the model does not support
        {**SERIES, "market": "Atlantis", "history": hist},                      # unsupported series
    ]
    for body in cases:
        r = client.post("/v1/predict", json=body)
        assert r.status_code == 422, body
        assert "error" in r.json() and "request_id" in r.json()
    assert "examples" in client.post("/v1/predict", json={**SERIES, "market": "Atlantis", "history": hist}).json()


def test_monitoring_loop_prediction_then_actual(client):
    r = client.post("/v1/forecast", json={**SERIES, "horizons": [1]}).json()
    target = r["forecasts"][0]["target_period"]
    obs = {**SERIES, "period": target, "price_kes_kg": r["naive_baseline"] * 1.02}
    assert client.post("/v1/observations", json=obs).status_code == 401              # API key required
    ok = client.post("/v1/observations", json=obs, headers={"X-API-Key": "secret"})
    assert ok.status_code == 201
    perf = client.get("/v1/monitoring/performance").json()
    assert perf["pairs"] == 1 and perf["by_horizon"]["1"]["n"] == 1
    assert client.get("/v1/monitoring/drift").json()["overall"] in {"ok", "warn", "alert"}
