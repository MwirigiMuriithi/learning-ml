# Machine Learning Engineering & Deployment: A Hands-On Course
### Phase 9 · Weeks 18–19 · From Trained Models to Tested, Containerized, and Monitored Production Services

> *"In data science, your product is a model. In machine learning engineering, your product is a dependable, monitored service."*

Welcome to **Phase 9** of the Machine Learning Roadmap! This repository contains a complete, 12-notebook practical curriculum teaching how to turn trained models into production-ready software systems.

Everything in this course uses real-world agricultural commodity price intelligence across Kenya (Nairobi, Mombasa, Kisumu, Nakuru, Eldoret) as its motivating application, providing the foundational **"Walking Skeleton"** that directly powers the Phase 10 Capstone in `bei-price-intelligence-capstone`.

---

## Quick Start (5 Minutes)

```bash
# 1. From the repository root, navigate into the course directory:
cd phase9-ml-engineering-deployment

# 2. Create and activate a virtual environment:
python3 -m venv .venv
source .venv/bin/activate          # On Windows: .venv\Scripts\activate

# 3. Install core dependencies:
pip install -r requirements.txt

# 4. Run the environment verification check:
python verify_setup.py

# 5. Launch Jupyter Lab and begin with Lesson 00:
jupyter lab notebooks/00_welcome_and_setup.ipynb
```

---

## What's Inside

```text
phase9-ml-engineering-deployment/
├── README.md              ← You are here
├── SYLLABUS.md            ← Day-by-day study plan, learning outcomes, and assessment
├── CHEATSHEET.md          ← Copy-pasteable syntax for FastAPI, Docker, Joblib, MLflow, PSI
├── GLOSSARY.md            ← Plain-English definitions of MLOps and ML engineering terms
├── requirements.txt       ← Pinned production and tutorial dependencies
├── verify_setup.py        ← Automated setup checker
├── course_utils.py        ← Helper library (check() self-checks, loaders, drift calculators)
├── generate_data.py       ← Reproducible dataset generator (pure standard library)
├── data/                  ← Datasets + DATA_CARDS.md (Maize, National Panel, Covariates, Drift Stream)
├── notebooks/             ← The 12 core tutorial notebooks (00 to 11)
└── solutions/             ← 12 fully worked solution notebooks matching every practice problem
```

---

## Course Map

| # | Notebook | Core Topic | ~Duration |
|:--:|:---|:---|:--:|
| **00** | [00_welcome_and_setup.ipynb](file:///home/mwirigimuriithi/once/ML/learn-ml/phase9-ml-engineering-deployment/notebooks/00_welcome_and_setup.ipynb) | Data Science vs. ML Engineering; environment verification; walking skeleton | 1.0 h |
| **01** | [01_model_persistence_and_serialization.ipynb](file:///home/mwirigimuriithi/once/ML/learn-ml/phase9-ml-engineering-deployment/notebooks/01_model_persistence_and_serialization.ipynb) | Joblib vs. Pickle; pipeline bundling; metadata model cards; eliminating train-serve skew | 1.8 h |
| **02** | [02_fastapi_fundamentals_and_schemas.ipynb](file:///home/mwirigimuriithi/once/ML/learn-ml/phase9-ml-engineering-deployment/notebooks/02_fastapi_fundamentals_and_schemas.ipynb) | REST API architecture; FastAPI lifespan; Pydantic v2 data contracts & validators | 2.0 h |
| **03** | [03_prediction_endpoints_and_inference_pipelines.ipynb](file:///home/mwirigimuriithi/once/ML/learn-ml/phase9-ml-engineering-deployment/notebooks/03_prediction_endpoints_and_inference_pipelines.ipynb) | Point predictions vs multi-step trajectories; uncertainty intervals; latency benchmarks | 2.2 h |
| **04** | [04_batch_inference_and_feature_stores.ipynb](file:///home/mwirigimuriithi/once/ML/learn-ml/phase9-ml-engineering-deployment/notebooks/04_batch_inference_and_feature_stores.ipynb) | Offline vs online feature stores; SQLite/Parquet lookups; inference lag generation | 2.0 h |
| **05** | [05_docker_containerization.ipynb](file:///home/mwirigimuriithi/once/ML/learn-ml/phase9-ml-engineering-deployment/notebooks/05_docker_containerization.ipynb) | Docker architecture; multi-stage builds (`python:3.11-slim`); non-root user security | 2.5 h |
| **06** | [06_docker_compose_and_service_orchestration.ipynb](file:///home/mwirigimuriithi/once/ML/learn-ml/phase9-ml-engineering-deployment/notebooks/06_docker_compose_and_service_orchestration.ipynb) | Multi-container stacks (API + Feature Store + Dashboard); `.env`; `/health` probes | 2.2 h |
| **07** | [07_experiment_tracking_with_mlflow.ipynb](file:///home/mwirigimuriithi/once/ML/learn-ml/phase9-ml-engineering-deployment/notebooks/07_experiment_tracking_with_mlflow.ipynb) | MLflow tracking; logging parameters, metrics, and artifact cards; champion/challenger registry | 2.2 h |
| **08** | [08_data_and_model_drift_monitoring.ipynb](file:///home/mwirigimuriithi/once/ML/learn-ml/phase9-ml-engineering-deployment/notebooks/08_data_and_model_drift_monitoring.ipynb) | Covariate drift (PSI, KS-test); concept drift; rolling MAE; automated retraining gates | 2.5 h |
| **09** | [09_testing_and_ci_cd_for_ml.ipynb](file:///home/mwirigimuriithi/once/ML/learn-ml/phase9-ml-engineering-deployment/notebooks/09_testing_and_ci_cd_for_ml.ipynb) | Automated testing (`pytest` + `httpx`); data schema tests; model invariance; GitHub Actions | 2.2 h |
| **10** | [10_interactive_dashboard_and_client_integration.ipynb](file:///home/mwirigimuriithi/once/ML/learn-ml/phase9-ml-engineering-deployment/notebooks/10_interactive_dashboard_and_client_integration.ipynb) | Streamlit dashboard; fan charts; calling FastAPI endpoints; live monitoring alerts | 2.0 h |
| **11** | [11_capstone_walking_skeleton_project.ipynb](file:///home/mwirigimuriithi/once/ML/learn-ml/phase9-ml-engineering-deployment/notebooks/11_capstone_walking_skeleton_project.ipynb) | **Phase 9 Capstone Challenge:** Complete end-to-end containerized prediction service | 5.0 h |

---

## How This Connects to Phase 10

In Phase 10, you build the **Kenya Food Price Intelligence Platform (`bei-price-intelligence-capstone`)**. 

Rather than treating deployment as an afterthought, this Phase 9 tutorial implements the **"Walking Skeleton"**: by Lesson 11, you will have a working, tested Docker container serving price forecasts for Nairobi maize. The Phase 10 Capstone simply scales this foundation to 150+ commodities, multi-market panels, advanced quantile neural networks, and live cloud deployment!
