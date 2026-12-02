# Phase 9 & Phase 10 Blueprint: Unified ML Engineering, Deployment & Capstone Architecture

## 1. Executive Summary

This blueprint defines the unified implementation and learning strategy for **Phase 9 (Machine Learning Engineering and Deployment)** and **Phase 10 (Capstone Project and Portfolio)**.

Rather than studying Phase 9 as disconnected, toy microservices and subsequently implementing Phase 10 independently, this blueprint synthesizes both phases into an **Engineering-First Production Capstone**: an end-to-end, containerized **Agricultural Commodity Price Intelligence & Forecasting Platform**.

By combining both phases:
1. Every engineering concept learned in Phase 9 (persistence, FastAPI, schemas, containerization, monitoring) is immediately anchored to a realistic business problem.
2. The Phase 10 capstone avoids ending as static Jupyter notebooks, graduating into a tested, production-grade API service with live inference, uncertainty intervals, and drift monitoring.

---

## 2. System Architecture

```mermaid
flowchart TD
    subgraph DataAndModels["1. Data & Model Science (Phase 10 Core)"]
        A["Clean Agricultural Market Data<br/>(Maize, Tomato, Beans, Potato)"] --> B["Feature Engineering & Lag Transform<br/>(Scikit-Learn / Pandas Pipeline)"]
        B --> C["Model Benchmark Suite<br/>(LightGBM, XGBoost, SARIMAX, LSTM)"]
        C --> D["Model Evaluation & Uncertainty Bands<br/>(Rolling Chronological CV)"]
    end

    subgraph ArtifactRegistry["2. Model Persistence & Versioning (Phase 9.1)"]
        D --> E["Joblib Serialized Pipelines<br/>(champion_model.joblib)"]
        D --> F["Model Metadata & Schema Cards<br/>(metadata.json)"]
    end

    subgraph ServingLayer["3. Production Prediction Service (Phase 9.2 - 9.3)"]
        E --> G["FastAPI Inference Application"]
        F --> G
        G --> H["Pydantic Data Contracts<br/>(Market, Commodity, Horizon Validation)"]
        G --> I["REST Endpoints<br/>(/health, /metadata, /predict, /forecast)"]
    end

    subgraph Operations["4. Containerization & MLOps (Phase 9.4 - 9.5)"]
        I --> J["Multi-Stage Docker Image<br/>(Non-root Python slim container)"]
        I --> K["Data & Concept Drift Monitoring<br/>(KS-test / PSI & Rolling MAE)"]
        I --> L["Interactive Visual Client<br/>(Streamlit / FastHTML Dashboard)"]
    end
```

---

## 3. Four-Milestone Curriculum and Implementation Plan

### Milestone 1: Model Selection, Persistence & Artifact Packaging
* **Focus**: Phase 10 model synthesis & Phase 9.1 persistence.
* **Key Tasks**:
  1. Extract the top-performing commodity forecasting pipelines from `agri-forecasting/` and `agri_price_experiment/`.
  2. Bundle end-to-end transformers: date parsing, rolling lag computation, seasonal decomposition, and estimator into a unified scikit-learn pipeline.
  3. Export model artifacts using `joblib` alongside structured metadata:
     - Model version, commit SHA, and training date.
     - Input feature schema (expected column types, bounds, categorical levels).
     - Performance benchmarks (MAE, RMSE, MAPE) across historical validation folds.
     - Empirical residual distributions for generating prediction intervals ($80\%$ and $95\%$).

### Milestone 2: Production REST API with FastAPI
* **Focus**: Phase 9.2 (Prediction APIs) & Phase 9.3 (Inference Pipelines).
* **Key Tasks**:
  1. Initialize FastAPI application with clean modular routing:
     - `GET /health`: Service liveness, readiness, and system uptime.
     - `GET /api/v1/metadata`: Supported markets, commodities, and active model versions.
     - `POST /api/v1/predict/point`: One-step-ahead spot price prediction ($t+1$).
     - `POST /api/v1/predict/forecast`: Multi-step trajectory ($h \in \{1, 2, 4, 8\}$ weeks) with upper and lower prediction intervals.
  2. Strict input validation using Pydantic:
     - Reject unsupported commodities or market IDs with informative HTTP 422 errors.
     - Validate input sequences for missing weeks, negative prices, or extreme outliers.
  3. Robust error handling, comprehensive logging, and auto-generated Swagger/OpenAPI docs (`/docs`).

### Milestone 3: Containerization, Testing & Packaging
* **Focus**: Phase 9.4 (Deployment & Containers).
* **Key Tasks**:
  1. Author a secure, multi-stage `Dockerfile`:
     - Base image: `python:3.11-slim` or `python:3.12-slim`.
     - Non-root user execution (`appuser`) for least-privilege security.
     - Minimal final image footprint without build dependencies or cache files.
  2. Orchestration with `docker-compose.yml`:
     - Expose API service on port `8000`.
     - Environment configuration via `.env` / environment variables.
  3. Automated testing suite (`pytest` + FastAPI `TestClient`):
     - Unit tests for feature extraction and pipeline transformation.
     - Integration tests validating all API routes, edge cases, and error payloads.
     - Performance checks: latency benchmarking under multi-request loads.

### Milestone 4: MLOps, Monitoring & Interactive Dashboard
* **Focus**: Phase 9.5 (MLOps, Drift Monitoring) & Phase 10 (Deliverables).
* **Key Tasks**:
  1. **Data Drift Detection**:
     - Implement statistical drift detection (e.g. Kolmogorov-Smirnov test, Population Stability Index) comparing incoming inference payloads against the training baseline.
     - Alert on sudden distributional shifts in market prices or weather features.
  2. **Performance Monitoring**:
     - Endpoint for logging actual realized market prices as ground truth arrives.
     - Real-time tracking of rolling MAE and forecast bias.
  3. **Interactive Frontend Dashboard**:
     - Lightweight Streamlit or web UI allowing agricultural planners and stakeholders to:
       - Select a crop (e.g., maize, beans, potatoes, tomatoes) and market location.
       - View historical price trends and visual forecast fan charts.
       - Compare model forecasts against simple moving-average baselines.

---

## 4. Proposed Directory Layout

```text
phase9-10-capstone-deployment/
├── README.md                           # Complete architecture guide, setup, and API docs
├── Dockerfile                          # Multi-stage production container
├── docker-compose.yml                  # Local container orchestration
├── requirements.txt                    # FastAPI, uvicorn, pydantic, joblib, scikit-learn
├── .dockerignore                       # Exclude checkpoints, tests, and caches
│
├── config/
│   └── settings.yaml                   # Model versions, threshold configs, supported commodities
│
├── models/                             # Versioned model artifacts
│   ├── champion_maize_pipeline.joblib
│   └── model_metadata.json
│
├── src/
│   ├── __init__.py
│   ├── api/
│   │   ├── __init__.py
│   │   ├── main.py                     # FastAPI entrypoint and lifespan management
│   │   ├── schemas.py                  # Pydantic request and response models
│   │   └── routes/
│   │       ├── __init__.py
│   │       ├── health.py               # Liveness and readiness probes
│   │       ├── metadata.py             # Model card and catalog inspection
│   │       └── forecast.py             # Prediction and trajectory endpoints
│   ├── service/
│   │   ├── __init__.py
│   │   ├── predictor.py                # Pipeline loader and inference engine
│   │   └── monitoring.py               # Statistical drift detector and metrics tracker
│   └── utils/
│       ├── __init__.py
│       └── formatting.py
│
├── tests/
│   ├── __init__.py
│   ├── conftest.py                     # Test fixtures and test client setup
│   ├── test_api.py                     # HTTP integration test suite
│   └── test_predictor.py               # Model prediction and invariant tests
│
└── app/
    └── dashboard.py                    # Interactive Streamlit stakeholder dashboard
```

---

## 5. Technology Stack

| Component | Technology | Rationale |
|---|---|---|
| API Framework | **FastAPI** | High performance, async native, automated OpenAPI/Swagger generation, standard in modern ML systems. |
| Schema Validation | **Pydantic v2** | Strong typing, zero-overhead input sanitization, descriptive client validation errors. |
| Model Serialization | **Joblib** | Native scikit-learn pipeline support with compressed numerical matrix storage. |
| Server Gateway | **Uvicorn** | Production-ready ASGI server supporting async request concurrency. |
| Containerization | **Docker** | Reproducible deployment across local, on-premise, or cloud cloud infrastructure. |
| Testing | **Pytest + HTTPX** | Industry standard Python unit and API testing. |
| Monitoring & Drift | **Custom Scipy / Evidently** | Statistical evaluation (KS-test, PSI) of inference features vs. training reference. |
| Visualization UI | **Streamlit** | Rapid, interactive frontend for non-technical agricultural stakeholders. |

---

## 6. Execution Roadmap

* **Step 1**: Set up project folder structure, configuration files, and `requirements.txt`.
* **Step 2**: Export production pipeline artifacts and metadata cards from existing Phase 7 and agricultural forecasting assets.
* **Step 3**: Implement Pydantic schemas and FastAPI route handlers (`/health`, `/metadata`, `/predict`).
* **Step 4**: Implement statistical drift detection utilities and logging.
* **Step 5**: Write comprehensive unit and integration tests (`pytest`).
* **Step 6**: Build and verify the Docker container locally.
* **Step 7**: Build the interactive stakeholder dashboard and compile the capstone technical report.
