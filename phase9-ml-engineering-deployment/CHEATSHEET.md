# Cheatsheet: Machine Learning Engineering & Deployment

A fast, copy-pasteable reference for common ML engineering patterns.

---

### 1. Model Persistence: Joblib + Metadata Card

```python
import joblib, json
from datetime import datetime

# 1. Save pipeline + metadata
artifact = {
    "pipeline": trained_pipeline,
    "metadata": {
        "model_name": "maize_price_forecaster",
        "version": "1.0.0",
        "trained_at": datetime.utcnow().isoformat(),
        "features": ["lag_1", "lag_2", "rolling_mean_4", "rainfall_mm", "fuel_price_kes"],
        "target": "wholesale_price",
        "metrics": {"mae": 2.45, "rmse": 3.12, "wape": 0.048},
        "residual_std": 2.85
    }
}
joblib.dump(artifact, "models/champion_model.joblib")

# 2. Load and unpack in serving layer
bundle = joblib.load("models/champion_model.joblib")
model = bundle["pipeline"]
meta = bundle["metadata"]
```

---

### 2. FastAPI + Pydantic v2 Production Service

```python
from contextlib import asynccontextmanager
from fastapi import FastAPI, HTTPException, status
from pydantic import BaseModel, Field
from typing import List, Literal
import joblib

# Global state loaded in lifespan
ml_models = {}

@asynccontextmanager
async def lifespan(app: FastAPI):
    # Load model once at startup (Readiness)
    ml_models["forecaster"] = joblib.load("models/champion_model.joblib")
    yield
    # Clean up resources on shutdown
    ml_models.clear()

app = FastAPI(title="Bei Price Intelligence API", version="1.0.0", lifespan=lifespan)

# Pydantic Request & Response Data Contracts
class PredictionRequest(BaseModel):
    market: Literal["Nairobi", "Mombasa", "Kisumu", "Nakuru", "Eldoret"] = "Nairobi"
    commodity: Literal["Dry White Maize", "Rosecoco Beans", "Irish Potatoes", "Tomatoes"]
    recent_prices: List[float] = Field(..., min_length=4, max_length=12, description="Last 4 to 12 weeks of prices (KES/kg)")
    rainfall_mm: float = Field(..., ge=0.0, le=500.0)
    fuel_price_kes: float = Field(..., gt=50.0, lt=350.0)

class ForecastResponse(BaseModel):
    horizon_weeks: int
    predicted_wholesale_price: float
    interval_80_lower: float
    interval_80_upper: float
    model_version: str

@app.get("/health", status_code=status.HTTP_200_OK)
def health_check():
    return {"status": "healthy", "model_loaded": "forecaster" in ml_models}

@app.post("/v1/predict", response_model=ForecastResponse)
def predict(payload: PredictionRequest):
    model = ml_models.get("forecaster")["pipeline"]
    meta = ml_models.get("forecaster")["metadata"]
    # Feature transform & inference
    features = [[payload.recent_prices[-1], payload.recent_prices[-2], sum(payload.recent_prices[-4:])/4.0, payload.rainfall_mm, payload.fuel_price_kes]]
    point_pred = float(model.predict(features)[0])
    margin = 1.282 * meta["residual_std"]  # 80% prediction interval
    return ForecastResponse(
        horizon_weeks=1,
        predicted_wholesale_price=round(point_pred, 2),
        interval_80_lower=round(max(0.0, point_pred - margin), 2),
        interval_80_upper=round(point_pred + margin, 2),
        model_version=meta["version"]
    )
```

---

### 3. Production Multi-Stage `Dockerfile`

```dockerfile
# Stage 1: Build & wheels
FROM python:3.11-slim AS builder
WORKDIR /app
RUN apt-get update && apt-get install -y --no-install-recommends gcc && rm -rf /var/lib/apt/lists/*
COPY requirements.txt .
RUN pip install --no-cache-dir --user -r requirements.txt

# Stage 2: Minimal runtime
FROM python:3.11-slim AS runner
WORKDIR /app
RUN groupadd -g 1000 appgroup && useradd -u 1000 -g appgroup -s /bin/bash -m appuser
COPY --from=builder /root/.local /home/appuser/.local
ENV PATH=/home/appuser/.local/bin:$PATH
COPY . .
RUN chown -R appuser:appgroup /app
USER appuser
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --retries=3 CMD curl -f http://localhost:8000/health || exit 1
CMD ["uvicorn", "src.main:app", "--host", "0.0.0.0", "--port", "8000"]
```

---

### 4. MLOps: Population Stability Index (PSI)

$$\text{PSI} = \sum_{i=1}^{K} \left( \text{Actual}_i - \text{Expected}_i \right) \times \ln\left(\frac{\text{Actual}_i}{\text{Expected}_i}\right)$$

```python
import numpy as np

def calculate_psi(expected, actual, buckets=10):
    percentiles = np.linspace(0, 100, buckets + 1)
    bins = np.percentile(expected, percentiles)
    bins[0], bins[-1] = -np.inf, np.inf
    exp_pct = np.histogram(expected, bins=bins)[0] / len(expected)
    act_pct = np.histogram(actual, bins=bins)[0] / len(actual)
    exp_pct = np.clip(exp_pct, 1e-4, 1.0)
    act_pct = np.clip(act_pct, 1e-4, 1.0)
    return np.sum((act_pct - exp_pct) * np.log(act_pct / exp_pct))

# Rules of Thumb:
# PSI < 0.10: Stable (no action)
# 0.10 <= PSI < 0.20: Moderate Shift (monitor closely)
# PSI >= 0.20: Significant Drift (retrain required)
```

---

### 5. Automated Testing with `pytest` & `httpx`

```python
import pytest
from httpx import AsyncClient, ASGITransport
from src.main import app

@pytest.mark.asyncio
async def test_predict_endpoint_success():
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as ac:
        payload = {
            "market": "Nairobi",
            "commodity": "Dry White Maize",
            "recent_prices": [45.0, 46.5, 47.0, 48.2],
            "rainfall_mm": 24.5,
            "fuel_price_kes": 178.50
        }
        res = await ac.post("/v1/predict", json=payload)
        assert res.status_code == 200
        data = res.json()
        assert "predicted_wholesale_price" in data
        assert data["interval_80_lower"] <= data["predicted_wholesale_price"] <= data["interval_80_upper"]

@pytest.mark.asyncio
async def test_validation_rejects_negative_price():
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as ac:
        payload = {"market": "Nairobi", "commodity": "Dry White Maize", "recent_prices": [-5.0, 40.0], "rainfall_mm": 10.0, "fuel_price_kes": 150.0}
        res = await ac.post("/v1/predict", json=payload)
        assert res.status_code == 422  # Unprocessable Entity
```
