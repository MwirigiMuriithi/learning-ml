# 🚀 Machine Learning Engineering & Deployment
### Phase 9 · Weeks 18–19 · *from a trained model to a deployed, monitored service*

> *"A model that lives only in a notebook is a very expensive screenshot."*

You already know how to **train** models. This course teaches the other half of the job: making them **useful** —
saving them, serving them over an API, packaging them in Docker, tracking experiments, and watching for drift once they're live.

You'll learn by doing: every lesson is a Jupyter notebook with explanations, analogies, runnable code, **"break it on purpose"** experiments,
**worked examples**, **graded exercises with collapsible hints**, and self-test questions. It ends with a **capstone project** — a complete prediction service
with an automated test-suite that tells you when you're done.

---

## 🎯 What you'll be able to do

By the end of the two weeks you can **deploy a trained model as a backend service that other applications can call**:

1. Persist, verify and version models (joblib/pickle, checksums, registries)
2. Build and test a **FastAPI** prediction service with validation, auth and consistent error handling
3. Build leak-proof **training and inference pipelines**, with data validation and quality gates
4. Package the service with **Docker**, configure it with environment variables, and understand cloud deployment
5. Track experiments with **MLflow**, manage a model registry, design CI/CD, and detect **data drift & model decay**

## 📦 What's inside

```
mle-course/
├── README.md                ← you are here
├── SYLLABUS.md              ← schedule, objectives, topic-coverage matrix, instructor notes
├── requirements.txt
├── notebooks/               ← 👈 START HERE: the lessons, with starter code for exercises
│   ├── 00_welcome_setup_big_picture.ipynb
│   ├── 01_model_persistence.ipynb
│   ├── 02_prediction_apis_fastapi.ipynb
│   ├── 03_data_and_model_pipelines.ipynb
│   ├── 04_docker_and_deployment.ipynb
│   ├── 05_mlops_tracking_registry_monitoring.ipynb
│   ├── 06_capstone_project_workbook.ipynb
│   ├── mle_utils.py         ← helper module (auto-grader, data loaders, server launcher, linters)
│   └── model_store.py       ← the model registry you build in Lesson 1
├── solutions/               ← the same notebooks, fully worked & executed (peek AFTER trying!)
├── data/                    ← datasets + the script that generated them (see data/README.md)
├── project/                 ← 🏆 capstone: README (the brief), starter/, solution/, model-card template
└── cheatsheets/             ← one-page summaries + glossary
```

## 🗺️ The lessons

| # | Notebook | You'll learn | Time |
|---|---|---|---|
| 0 | **Welcome & Big Picture** | the notebook→product gap, environment setup, the auto-grader, the data | 1–1.5 h |
| 1 | **Model Persistence** | serialization, joblib vs pickle, 💥 pickle security, 💥 training/serving skew, metadata, semantic versioning, a model store with rollback | 3 h |
| 2 | **Prediction APIs (FastAPI)** | HTTP & REST, Pydantic validation, loading a model once, error handling, `TestClient`/pytest, being the client | 4–5 h |
| 3 | **Data & Model Pipelines** | leakage, `ColumnTransformer`, custom transformers, 💥 the pickle-in-a-notebook trap, data validation, training CLI, inference pipeline, scheduled retraining & promotion gates | 4–5 h |
| 4 | **Docker & Deployment** | containers, Dockerfile line by line, layer caching, config & secrets, serving strategies, capacity planning, cloud fundamentals | 4–5 h |
| 5 | **MLOps** | reproducibility, MLflow tracking & registry, CI/CD/CT, monitoring, PSI/KS drift, 💥 how AUC hides model decay | 5–6 h |
| 6 | **🏆 Capstone: ChurnGuard** | everything, on your own — with a live progress dashboard | 12–20 h |

Each lesson contains **~5–8 exercises** (⭐ → 🌶️) graded by an auto-checker, plus a quiz. All exercises have collapsible hints; full solutions are in `solutions/`.

## ⚡ Quick start

```bash
cd mle-course
python -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cd notebooks
jupyter lab                          # open 00_welcome_setup_big_picture.ipynb
```
* **Python 3.10+** required (3.12 recommended). **Docker** is optional until Lesson 4 / the capstone — everything Docker-related that *can* be checked without Docker is.
* Run each notebook **top to bottom**. Lessons 2–5 build on files created by earlier lessons (they include safety nets if you skip ahead).
* Notebooks write into `notebooks/workspace/` — safe to delete at any time.
* Jupyter must be started **from the `notebooks/` folder** (some cells use relative paths like `workspace/...`).

## 🧪 How the exercises work
```python
check("predictions are identical", lambda: np.array_equal(a, b), hint="…")   # ✅ PASS / ❌ FAIL + hint
scoreboard()                                                                  # Scoreboard: 6/7 checks passed  ██████░
```
Try each exercise for ~10 minutes, then open **💡 Hint 1**, then **Hint 2**… Peek at `solutions/` last.
Look for **🔮 Predict** (guess before running), **💥 Break it** (deliberate errors you *will* meet in real life), and **🧠 Check your understanding**.

## 📊 Datasets (all synthetic, generated by `data/generate_data.py`)
| File | Rows | Used for |
|---|---|---|
| `telco_churn.csv` | 5,000 | the running example: churn classification (with realistic missing values) |
| `churn_production_stream.csv` | 6,000 | **12 weeks of "production" data** — drift begins in week 6 — for Lessons 3, 5, 6 |
| `house_prices.csv` | 2,000 | regression practice in the exercises |

## 🛟 Troubleshooting
| Problem | Fix |
|---|---|
| `ModuleNotFoundError: mle_utils` | start Jupyter from `notebooks/` (or `solutions/`) |
| `%%writefile workspace/...` fails | same cause — the working directory must be the notebook's folder |
| Lesson 4/5/6 says "run Lesson 2 first" | run the earlier notebook top-to-bottom |
| A cell that starts a server hangs or errors | run the *stop server* cell (or restart the kernel); servers are started on random free ports |
| `StarletteDeprecationWarning` / httpx warning | harmless; upgrade `httpx` if you like |
| MLflow warnings about artifact paths / `skops` | explained in Lesson 5; harmless |
| MLflow `ImportError` mentioning `sqlalchemy` | version mismatch: `pip install -U mlflow` (or `pip install "sqlalchemy<2.1"`) |
| Port already in use | the notebooks pick free ports automatically; for manual `uvicorn`, pass `--port 8001` |
| Behaviour differs with very old libraries | use the versions in `requirements.txt` (or newer) |

## 📜 Licence & notes
Free for learning and teaching. All data is synthetic — no real customers. Cloud/CI commands shown in the lessons are illustrative: always check the current official documentation of the tool or provider.
