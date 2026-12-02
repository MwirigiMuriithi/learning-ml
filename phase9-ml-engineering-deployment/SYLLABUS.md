# Syllabus: Phase 9: Machine Learning Engineering & Deployment (Weeks 18–19)

**Goal.** Learn how to turn trained machine learning models into tested, containerized, production-grade prediction services with live monitoring and CI/CD.

**Total effort:** ≈ 32 hours of focused work (lessons + hands-on coding + containerization labs). Two calendar weeks at ~2.5–3 hours/day for 12 sessions.

---

## Learning Outcomes: By the end you will be able to…
1. **Serialize and version** complete preprocessing and modeling pipelines using `joblib` without train-serve skew.
2. **Build high-performance REST APIs** using **FastAPI** with strict **Pydantic v2** data contracts and lifecycle management.
3. **Serve multi-horizon probabilistic forecasts** with calibrated 80% and 95% prediction intervals.
4. **Architect feature stores and batch pipelines** preventing data leakage at inference time.
5. **Containerize prediction services with Docker** using secure multi-stage builds and non-root users.
6. **Orchestrate microservices** (API, Database, MLflow, Dashboard) using **Docker Compose**.
7. **Track experiments and manage model lifecycles** (Staging, Champion, Challenger) using **MLflow Model Registry**.
8. **Detect covariate and concept drift** in production using **PSI** (Population Stability Index) and the **two-sample KS-test**.
9. **Write comprehensive automated test suites** (`pytest`, `httpx`, schema validation, performance regression).
10. **Deliver the "Walking Skeleton" capstone**: a production-grade Kenya agricultural price intelligence microservice.

---

## Day-by-Day Session Plan (12 Sessions)

| Session | Notebook | Focus | Output & Deliverable |
|:--:|:---|:---|:---|
| **1** | **00 Welcome & Setup** | Transition from Data Science to ML Engineering; verify dependencies; walking skeleton concept | Clean environment check; train-inference contract warm-up |
| **2** | **01 Persistence & Serialization** | `joblib` vs `pickle`; pipeline bundling; metadata model cards (`metadata.json`); avoiding train-serve skew | Serialized multi-horizon commodity forecasting artifact |
| **3** | **02 FastAPI & Data Contracts** | REST architecture; lifespan management; Pydantic v2 schemas; field bounds, enums, 422 errors | Validated REST service with auto-generated OpenAPI `/docs` |
| **4** | **03 Prediction Endpoints** | Stateless (`/predict/point`) vs stateful (`/predict/forecast`); uncertainty intervals; latency benchmarking | Live async prediction service returning fan charts and intervals |
| **5** | **04 Batch Inference & Feature Stores** | Offline vs online feature stores; SQLite/Parquet lookups; inference lag generation without leakage | High-throughput batch scoring script + SQLite feature store |
| **6** | **05 Docker Containerization** | Docker anatomy; caching layers; multi-stage builds; `python:3.11-slim`; non-root `appuser` | Fully containerized prediction service running in Docker |
| **7** | **06 Docker Compose & Services** | Multi-container architecture; `.env` configuration; API + feature store + dashboard + `/health` probes | Multi-service orchestration with automated health checks |
| **8** | **07 MLflow Tracking & Registry** | Tracking runs, parameters, metrics, artifact cards; model registry; champion/challenger promotions | MLflow server with logged runs and registered champion model |
| **9** | **08 Drift Monitoring & Retraining** | Covariate shift (PSI, KS-test); concept drift; rolling MAE; automated retraining gate | Automated drift detector flagging simulated market shocks |
| **10** | **09 Testing & CI/CD for ML** | Unit & integration testing with `pytest` + `httpx`; data contract invariance; GitHub Actions workflow | Automated CI/CD test suite verifying API and model invariants |
| **11** | **10 Interactive Client & Dashboard** | Building a Streamlit web UI; calling FastAPI endpoints; price fan charts; health & drift alerts | Running stakeholder dashboard connected to the backend API |
| **12** | **11 Capstone Walking Skeleton** | **Phase 9 Capstone Challenge:** End-to-end integration of a trained model, FastAPI, Docker, and drift monitor | Deployed, tested, containerized service ready for Phase 10 |

---

## How Each Lesson is Built
1. **Header**: Realistic duration, explicit objectives, and prerequisite connections.
2. **System Architecture**: High-level visual flow and production trade-offs.
3. **Worked Code**: Clean, production-style Python with comprehensive inline comments.
4. **🤔 Pause & Predict**: Active-recall conceptual checks to test understanding before running code.
5. **🧩 Practice Problems**: ⭐ Warm-up · ⭐⭐ Standard · ⭐⭐⭐ Challenge with automated `check()` self-checks.
6. **⚠️ Production Traps & Antipatterns**: Common engineering mistakes (silent failures, memory leaks, data leakage).
7. **📌 Recap & Exit Ticket**: Summary and key takeaways.
