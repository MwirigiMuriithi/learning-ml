# 🏆 Capstone Project — **ChurnGuard**
### *Turn a trained model into a deployable, tested, tracked and monitored prediction service*

> **The brief.** You've just joined **TelcoCo** as an ML engineer. A data scientist left you a churn model idea and a CSV.
> The retention team wants a **service** their call-centre app can ask — *"how likely is this customer to leave?"* —
> and the head of engineering wants proof that it's **safe to run**: tested, containerised, versioned, and watched for drift.
>
> You have two weeks of lessons behind you. This is where it all comes together.

| | |
|---|---|
| ⏱️ **Time** | 12–20 hours (a long weekend, or spread over a week) |
| 🧰 **You need** | Python 3.10+, `pip install -r requirements-dev.txt`. Docker is needed *only* to actually build/run the image (the tests check your Dockerfile without it) |
| 🎯 **Outcome** | A repository you can show in an interview: *"I deployed a model as a backend service — here's the API, the tests, the Docker image, the experiment tracking and the drift monitor."* |

---

## 1. What you'll build

```
                          ┌───────────────────────────────────────────────────────────────┐
  data/telco_churn.csv ─▶ │ TRAINING PIPELINE   (src/churnguard/train.py)                 │
                          │  load ─▶ VALIDATE ─▶ split ─▶ fit ─▶ evaluate ─▶ QUALITY GATE │──▶ artifacts/churn/v1.0.0/
                          │                                         │                     │      model.joblib + metadata.json
                          │                                         └─▶ MLflow (optional) │
                          └───────────────────────────────────────────────────────────────┘
                                                                                                         │ baked into
  call-centre app ──HTTP/JSON──▶ ┌────────────────────────────────────────────┐                         ▼
  (curl, notebook, anything)     │ PREDICTION API  (src/churnguard/api.py)    │◀──── Docker image: churnguard:1.0.0
                                 │  /health  /model/info  /predict  /predict/batch                       │
                                 │  validation · auth · error envelope · logs │                         ▼
                                 └────────────────────┬───────────────────────┘                  cloud / docker compose
                                                      │ every prediction
                                                      ▼
                                          predictions.jsonl ──▶ DRIFT MONITOR (src/churnguard/monitoring.py)
                                                                  PSI per feature  ·  scripts/drift_report.py
```

### Repository layout
```
starter/  (YOU WORK HERE)                      solution/  (reference - peek only after you've tried!)
├── README.md → (this file lives one level up)
├── Makefile                                    same layout, every TODO filled in
├── requirements.txt / requirements-dev.txt
├── pytest.ini
├── Dockerfile                  ← you write (M4)
├── .dockerignore               ← you write (M4)
├── docker-compose.yml          ← you write (M4)
├── .github/workflows/ci.yml    ← you write (M3)
├── data/                       telco_churn.csv · churn_production_stream.csv
├── scripts/drift_report.py     (provided)
├── src/churnguard/
│   ├── config.py               ← TODO (M2)   typed settings from environment variables
│   ├── data.py                 ← TODO (M1)   validate_frame()
│   ├── features.py             provided      custom transformer
│   ├── pipeline.py             ← TODO (M1)   build_pipeline()
│   ├── store.py                provided      versioned model store (your Lesson 1 ModelStore)
│   ├── train.py                ← TODO (M1, M5)
│   ├── schemas.py              ← TODO (M2)   CustomerFeatures
│   ├── api.py                  ← TODO (M2, M6)
│   └── monitoring.py           ← TODO (M6)   PredictionLogger, PSI, drift_report
└── tests/                      the SPEC. Read them: they tell you exactly what "done" means.
    └── test_extra.py           ← you write ≥ 3 tests (M3)
```

---

## 2. How this project works

1. **The tests are the specification.** Every behaviour the service must have is encoded in `tests/`. Make them pass, milestone by milestone.
2. **Markers** group tests by milestone: `pytest -m m1`, `-m m2` … (or `make test-m1`). Work in order; M2 needs M1.
3. **Read the failure messages.** Starter stubs raise `NotImplementedError("TODO (M1): ...")` — the message *is* the instruction.
4. **Docstrings are requirements.** Each TODO function has a docstring listing exactly what it must do.
5. **Hints** are in collapsible sections below. Try for 20 minutes before opening one.
6. Use **git** from the start. Commit after every green milestone — your history is part of the portfolio.

### Quick start
```bash
cd starter
python -m venv .venv && source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements-dev.txt
export PYTHONPATH=src                                    # Windows PowerShell: $env:PYTHONPATH="src"
pytest -q                                                # everything fails — that's the starting line!
```
> `make` is optional. If you don't have it, the Makefile is just documentation of the commands.

---

## 3. Milestones

Each milestone ends with a command that tells you whether you're done.

### 🟦 Milestone 1 — Data validation & the training pipeline   *(≈ 2–3 h · 12 pts)*
**Goal:** a command that turns a CSV into a versioned, quality-gated model artifact.

- [ ] `data.validate_frame` — detect every kind of bad data and report *all* problems at once
- [ ] `pipeline.build_pipeline` — feature engineering → preprocessing → model as **one** Pipeline
- [ ] `train.train` — load+validate → split → fit → evaluate → **quality gate** → save a versioned artifact with metadata
- [ ] Run it: `python -m churnguard.train --data data/telco_churn.csv --store artifacts --seed 42`

**Done when:** `pytest -m m1` is green and `artifacts/churn/v1.0.0/` exists.

<details><summary>💡 Hint 1 — where to start</summary>

Open Lesson 3 (`03_data_and_model_pipelines.ipynb`). `validate_frame` is `validate_churn_frame`, `build_pipeline` is the same function, and `train` is the same
`train` — minus the CLI. Port them, then adapt names. Start with `validate_frame`: the tests in `tests/test_data.py` list every case.
</details>
<details><summary>💡 Hint 2 — the order inside train()</summary>

`load_data` (it already validates) → `split_xy` → `train_test_split(..., test_size=test_size, random_state=seed, stratify=y)` → `build_pipeline(model, seed).fit(X_tr, y_tr)` →
`evaluate(pipe, X_te, y_te)` → *if `roc_auc < min_auc`: raise `ModelQualityError` **before** saving anything* → `ModelStore(store_root).save(...)` → return the summary dict.
</details>
<details><summary>💡 Hint 3 — "my reproducibility test fails"</summary>

Is `random_state=seed` passed to **both** `train_test_split` **and** the estimator (via `build_pipeline(model, seed)`)? Logistic regression is deterministic, so a failure there is almost always the split.
</details>

---

### 🟩 Milestone 2 — The prediction API   *(≈ 3–4 h · 20 pts)*
**Goal:** a FastAPI service exposing the contract in §4.

- [ ] `config.Settings` — typed, validated settings from `CHURNGUARD_*` environment variables
- [ ] `schemas.CustomerFeatures` — strict request validation
- [ ] `api.py`: load model in `lifespan`; `/health`; `/model/info`; `/predict`; `/predict/batch`; API-key auth; the three exception handlers

**Done when:** `pytest -m m2` is green. Then try it for real:
```bash
make train && uvicorn churnguard.api:app --reload       # open http://127.0.0.1:8000/docs
```

<details><summary>💡 Hint 1 — start with the easy wins</summary>

`Settings` and `CustomerFeatures` are almost copy-paste from Lessons 4 and 2. Then `lifespan`, then `/health`. Tests give feedback after each one.
</details>
<details><summary>💡 Hint 2 — "everything is a 503"</summary>

Your `lifespan` isn't setting `app.state.model`/`app.state.meta`, or loading raises. Run `uvicorn` and read the log — `logger.exception` prints the real reason. `ModelStore.load(name, version)` returns **`(model, metadata)`**.
</details>
<details><summary>💡 Hint 3 — auth</summary>

`settings.api_key` is `None` unless configured → allow everything. Otherwise compare the header to `settings.api_key.get_secret_value()` with `secrets.compare_digest`; raise `HTTPException(401, "Invalid or missing API key")`.
`/health` must stay **open** (it doesn't use the dependency).
</details>
<details><summary>💡 Hint 4 — the error handlers</summary>

Lesson 2 §6 has all three. The details: `err["loc"][1:]` drops the leading `"body"`; for malformed JSON (`err["type"] == "json_invalid"`) use the field name `"body"`.
</details>

---

### 🟨 Milestone 3 — Your tests & a CI workflow   *(≈ 1–2 h · 10 pts)*
**Goal:** prove it keeps working — automatically.

- [ ] `tests/test_extra.py`: write **≥ 3 meaningful tests of your own** (each with an `assert`)
- [ ] `.github/workflows/ci.yml`: on push + pull request → install → `pytest`; then a job that trains a model and runs `docker build`

**Done when:** `pytest -m m3` is green. *(Bonus: push to GitHub and watch the workflow run green.)*

<details><summary>💡 Hint — what makes a good extra test?</summary>

Test something the provided tests **don't**: a boundary (`tenure_months=0` and `120`), a behaviour (*more support calls ⇒ not lower risk*), a failure mode, a helper you wrote.
A test that can't fail is worthless — re-read Lesson 2, Exercise 6.
</details>

---

### 🟧 Milestone 4 — Docker   *(≈ 2 h · 10 pts)*
**Goal:** `docker run -p 8000:8000 churnguard:1.0.0` just works.

- [ ] `Dockerfile` (slim pinned base · deps before code · non-root · HEALTHCHECK · exec-form CMD on `0.0.0.0`)
- [ ] `.dockerignore`
- [ ] `docker-compose.yml`

**Done when:** `pytest -m m4` is green. **If you have Docker**, also really run it:
```bash
make train
docker build -t churnguard:1.0.0 .
docker run --rm -p 8000:8000 -e CHURNGUARD_API_KEY=secret churnguard:1.0.0
curl http://localhost:8000/health
```

<details><summary>💡 Hint — the project-specific bits</summary>

The package lives in `src/`, so the image needs `COPY src/ ./src/` **and** `ENV PYTHONPATH=/app/src`. The model store is `./artifacts` → `COPY artifacts/ ./artifacts/` and `ENV CHURNGUARD_STORE_DIR=/app/artifacts`.
Everything else is Lesson 4, section 4.
</details>

---

### 🟪 Milestone 5 — Experiment tracking with MLflow   *(≈ 1 h · 5 pts)*
**Goal:** every training run can be recorded and compared.

- [ ] `train.log_run_to_mlflow` + call it from `train` when `mlflow_tracking_uri` is given
- [ ] Try: `python -m churnguard.train ... --mlflow-uri sqlite:///mlflow.db` three times with different `--model`/`--seed`, then `mlflow ui --backend-store-uri sqlite:///mlflow.db`

**Done when:** `pytest -m m5` is green.

<details><summary>💡 Hint</summary>

Params `{"model_type", "seed", "test_size"}`, the metrics dict, tags `{"model_version", "data_hash"}` (take the hash from `store.metadata(name, version)["training_data_hash"]`, first 12 chars), and `mlflow.sklearn.log_model(pipeline, name="model", serialization_format="cloudpickle")`.
</details>

---

### 🟥 Milestone 6 — Monitoring & drift   *(≈ 2–3 h · 8 pts)*
**Goal:** know when the world has changed.

- [ ] `monitoring.PredictionLogger.log` — JSON-lines prediction log; wire it into `/predict` and `/predict/batch` (already hinted in `api.py`)
- [ ] `psi_numeric`, `psi_categorical`, `drift_report`
- [ ] Run `make drift` (week 11 vs training data) and **read the result**: which features moved?

**Done when:** `pytest -m m6` is green and `python scripts/drift_report.py --reference data/telco_churn.csv --current data/churn_production_stream.csv --week 3` exits 0 while `--week 11` exits 1.

<details><summary>💡 Hint</summary>

All three PSI pieces are in Lesson 5, §6 — read the formula and the sample-size warning. Remember: reference-based **quantile** bin edges with open ends (`-inf`, `+inf`), and drop NaNs first.
</details>

---

### 📝 Milestone 7 — Document & present   *(manual · 35 pts)*
- [ ] A **README** for *your* repo: what it is, how to run it (train → test → run → Docker), the API with example `curl`s, the architecture
- [ ] A **model card** — copy `MODEL_CARD_TEMPLATE.md`, fill every section honestly (include metrics **by segment**: e.g. contract type)
- [ ] A **demo transcript**: terminal output (or a short screen recording) showing train → API call → drift report on week 3 vs week 11
- [ ] A **reflection** (½ page): what was hardest? What would break first in production? What would you build next?

---

## 4. The API contract

| Endpoint | Auth | Success | Errors |
|---|---|---|---|
| `GET /health` | open | `200 {"status":"ok","model_loaded":true,"model_version":"v1.0.0"}` | `503 {"status":"unhealthy","model_loaded":false}` |
| `GET /model/info` | key* | `200 {name, version, created_at, metrics, features}` | 401, 503 |
| `POST /predict` | key* | `200 {churn_probability, churn_prediction, risk_band, threshold, model_name, model_version}` | 401, 422, 503, 500 |
| `POST /predict/batch` | key* | `200 {count, predictions:[…]}` (1–500 customers; same order) | 401, 422, 503, 500 |

\* *Required only if `CHURNGUARD_API_KEY` is set; sent in the `X-API-Key` header.*

**Every** response carries `X-Request-ID`. **Every** error uses one envelope:
```json
{"error": "validation_error", "details": [{"field": "customers.1.contract", "message": "Input should be 'Month-to-month', 'One year' or 'Two year'"}]}
{"error": "http_error",       "message": "Invalid or missing API key"}
{"error": "internal_error",   "message": "Something went wrong on our side."}
```
`risk_band`: `low` < 0.3 ≤ `medium` < 0.6 ≤ `high`. `churn_prediction` is `"Yes"` when probability ≥ threshold.

## 5. Configuration (environment variables)

| Variable | Default | Meaning |
|---|---|---|
| `CHURNGUARD_STORE_DIR` | `artifacts` | model store root |
| `CHURNGUARD_MODEL_NAME` | `churn` | model to serve |
| `CHURNGUARD_MODEL_VERSION` | `current` | `current` (pointer / newest) or e.g. `v1.0.0` |
| `CHURNGUARD_THRESHOLD` | `0.5` | probability cut-off, 0–1 |
| `CHURNGUARD_API_KEY` | *(unset)* | enables authentication when set |
| `CHURNGUARD_LOG_LEVEL` | `INFO` | `DEBUG` / `INFO` / `WARNING` / `ERROR` |
| `CHURNGUARD_PREDICTION_LOG_PATH` | *(unset)* | when set, every prediction is appended as a JSON line |

---

## 6. Grading rubric (100 points)

| Area | Points | How it's assessed |
|---|---|---|
| M1 Data & training | 12 | `pytest -m m1` |
| M2 API | 20 | `pytest -m m2` |
| M3 Tests & CI | 10 | `pytest -m m3` + quality/meaning of your 3 tests |
| M4 Docker | 10 | `pytest -m m4` (+ really builds & runs, if you have Docker) |
| M5 MLflow | 5 | `pytest -m m5` |
| M6 Monitoring | 8 | `pytest -m m6` |
| Code quality | 10 | readable, small functions, docstrings, no dead code, sensible commits |
| README + model card | 10 | someone new can run your project in 10 minutes; the card is honest about limits |
| Demo + reflection | 15 | working transcript/recording; thoughtful reflection (see questions below) |
| **Total** | **100** | |

> **Automated 65 · Reviewed 35.** Hitting 65/65 on the tests means *the service works*. The other 35 is what turns it into engineering.

### Reflection questions (pick 3)
1. The API validates inputs *and* the pipeline's encoder ignores unknown categories. Why have both?
2. Where in your project could training/serving skew sneak in, and what stops it?
3. If your drift monitor fires, what are the first three things you'd check before retraining?
4. Your quality gate uses ROC-AUC. In Lesson 5 we saw AUC hide model decay. What would you add?
5. What's the blast radius if someone uploads a malicious `model.joblib` to your artifact store? How do you reduce it?
6. What would you need to change to serve this at 1,000 requests/second?

---

## 7. 🌶️ Stretch goals (optional — and great for a portfolio)

| Goal | Idea |
|---|---|
| **Automated retraining** | `scripts/retrain.py` implementing the champion/challenger gate (Lesson 3) + a scheduled GitHub Actions workflow (`cron: "0 2 * * 1"`) |
| **Metrics endpoint** | Expose `/metrics` in Prometheus format: request count, latency histogram, prediction-probability histogram |
| **Canary routing** | Serve two model versions; send N% of traffic to the challenger (header or random split); log which version answered |
| **Shadow mode** | Score every request with a second model, log both, return only the champion's answer |
| **Explanations** | `/explain` returning the top-3 features pushing a score up/down (e.g. logistic-regression coefficients × scaled value, or SHAP) |
| **Deploy it** | Push the image to a registry and run it on a container platform (Cloud Run / App Runner / Container Apps / Render) with a secret API key and a budget alert |
| **Load test** | Use `locust` or `hey` to find the requests/second at which p95 latency exceeds 200 ms; then tune workers |
| **Rate limiting** | Per-API-key limits (in-memory token bucket) returning 429 |
| **Calibration monitor** | Add weekly log-loss + calibration gap monitoring from joined labels (Lesson 5 §7) |
| **Data contract** | Replace `validate_frame` with `pandera` or Great Expectations |

## 8. Troubleshooting

| Symptom | Fix |
|---|---|
| `ModuleNotFoundError: churnguard` | `export PYTHONPATH=src` (PowerShell: `$env:PYTHONPATH="src"`) — `pytest.ini` already sets it for pytest |
| Everything errors with `NotImplementedError` | That's the starter working as designed. Read the message; it names the milestone and the function |
| M2 tests error on a fixture | Milestone 1 must pass first (the fixtures train a model) |
| `StarletteDeprecationWarning` / httpx warning | Harmless — the tests ignore it. Upgrade `httpx` if you like |
| `docker build` can't find `artifacts/` | Run `make train` (or the train command) **before** building |
| Port 8000 already in use | `uvicorn ... --port 8001`, or `docker run -p 8001:8000 ...` |
| MLflow `ImportError` mentioning `sqlalchemy` | `pip install -U mlflow` (or `pip install "sqlalchemy<2.1"`) |
| MLflow creates `mlruns/` everywhere | Run from the project root; both `mlruns/` and `mlflow.db` are git- and docker-ignored |
| Windows: `make` not found | Run the commands from the Makefile directly |

## 9. Submission checklist
- [ ] `pytest -q` → all green (screenshot / CI badge)
- [ ] `docker build` & `docker run` demonstrated (or compose)
- [ ] Repo contains: README, model card, demo transcript, reflection
- [ ] No secrets, no `.env`, no `mlruns/` committed
- [ ] Git history shows incremental commits per milestone

*Good luck — and remember: the goal isn't to finish fastest. It's to build something you'd be comfortable being on call for.* 🚀
