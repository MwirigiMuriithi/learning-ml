# Syllabus — Phase 9: Machine Learning Engineering & Deployment
**Duration:** Weeks 18–19 (≈ 40–55 learning hours, including the capstone)

## Course description
Students who can already train and evaluate models learn to turn them into **usable software systems**: persisted and versioned artifacts, web APIs,
repeatable pipelines, Docker images, tracked experiments, and monitored services. The course is built around one running problem (telecom churn) and
ends with a capstone service verified by an automated test-suite.

**Prerequisites:** Python (functions, classes, type hints), pandas, scikit-learn (`fit`/`predict`, pipelines basics), command-line basics.

## Learning outcomes
After this course students can:
1. **Persist** trained models safely (joblib/pickle), explain serialization and its security risks, and **version** artifacts with metadata and checksums.
2. **Build** a prediction API with FastAPI: REST design, request validation, prediction endpoints, response formatting, error handling, authentication, and tests.
3. **Automate** preprocessing, training and inference with pipelines; validate data; gate model quality; explain scheduled retraining and promotion.
4. **Containerise** a model service with Docker; configure it by environment; compare serving strategies; describe cloud deployment.
5. **Operate** models: track experiments (MLflow), use a model registry, design CI/CD, ensure reproducibility, and **monitor** for data drift and model decay.
6. **Deliver** an end-to-end service that another application can consume.

## Topic-coverage matrix (Phase 9 outline → where it is taught)
| Phase 9 topic | Lesson & section | Hands-on |
|---|---|---|
| **1. Model persistence** | | |
| Saving / loading trained models | L1 §3–4, §6 | Ex 1.1, 1.4 |
| Model serialization | L1 §3, §5 | pickle bytes demo, `pickletools` |
| Joblib and Pickle | L1 §3–5 | benchmark table, 💥 pickle security demo |
| Model versioning | L1 §7–8; L5 §4 | `ModelStore`, Ex 1.2, 1.3, 1.5 (rollback) |
| **2. Building prediction APIs** | | |
| FastAPI | L2 §3, §6 | hello app, full churn service |
| REST APIs | L2 §1–2, §4 | endpoint design table, live requests |
| Request validation | L2 §5 | Pydantic schemas, Ex 2.1 |
| Prediction endpoints | L2 §6–7 | Ex 2.2, 2.4 |
| Response formatting | L2 §6 | `response_model`, error envelope |
| Error handling | L2 §6, §8 | 💥 bad-request tour, Ex 2.3, 2.5, 2.6 |
| **3. Data and model pipelines** | | |
| Automated preprocessing | L3 §2–4 | leakage demo, `ColumnTransformer`, Ex 3.1, 3.2 |
| Training pipelines | L3 §5 | `churn_ml.train` CLI, quality gate, Ex 3.3 |
| Inference pipelines | L3 §6 | `Predictor`, Ex 3.4 |
| Scheduled retraining concepts | L3 §7 | champion/challenger, cron, Ex 3.5, 3.6 |
| **4. Deployment** | | |
| Docker | L4 §1–7 | Dockerfile lint, layer-cache simulator, Ex 4.1, 4.2, 4.5, 4.6 |
| Environment configuration | L4 §8 | `pydantic-settings`, Ex 4.3 |
| Model serving | L4 §9 | strategy tables, capacity planning, Ex 4.4 |
| Cloud deployment fundamentals | L4 §11 | deployment pipeline, platform ladder, checklists |
| **5. MLOps** | | |
| Experiment tracking, MLflow | L5 §3 | 7 tracked runs, Ex 5.2 |
| Model registry | L5 §4 | aliases, promote/rollback, Ex 5.3 |
| Model monitoring | L5 §6–7 | weekly metrics, Ex 5.5, 5.7 |
| Data drift / model drift | L5 §6–7 | PSI/KS on the 12-week stream, Ex 5.4, 5.6 |
| Reproducibility | L5 §2 | fingerprints, Ex 5.1 |
| CI/CD concepts | L5 §5 | workflow YAML, Ex 5.8 |
| **Practical assignment** | L2 + L4 + **L6 capstone** | train → save → FastAPI → `/predict` → Docker |

## Two-week schedule
| Day | Week 18 | Week 19 |
|---|---|---|
| **Mon** | L0 Welcome · L1 §1–5 (serialization, joblib, 💥 security) | L4 §1–7 (Docker, Dockerfile, caching) |
| **Tue** | L1 §6–10 (skew, versioning, store) + exercises | L4 §8–12 (config, serving, cloud) + exercises |
| **Wed** | L2 §1–6 (HTTP/REST, Pydantic, FastAPI service) | L5 §1–4 (reproducibility, MLflow, registry) |
| **Thu** | L2 §7–12 (client, errors, testing) + exercises | L5 §5–9 (CI/CD, monitoring, drift) + exercises |
| **Fri** | L3 (pipelines, training, retraining) + exercises | 🏆 L6 Capstone kick-off (M1–M2) |
| **Weekend** | review / catch-up | Capstone M3–M7, demo |

*Tight on time? Core path (≈ 28 h): all lessons' ⭐/⭐⭐ exercises + capstone M1, M2, M4. Skip 🌶️ items and M5/M6 (or do them as stretch).*

## Assessment (suggested)
| Component | Weight | Notes |
|---|---|---|
| Lesson exercises (auto-graded scoreboards) | 25% | submit the executed notebooks; the ⭐⭐⭐/🌶️ items can be bonus |
| Quizzes / design questions | 10% | |
| **Capstone — automated** | 30% | `pytest` score via the dashboard (65 pts → scaled) |
| **Capstone — reviewed** | 25% | code quality, README, model card, demo |
| Reflection & discussion | 10% | |

## Instructor notes
**Pedagogical shape.** Each lesson follows *story → mental model → live demo → break it → build it → exercises → recap*. The "break it" moments (pickle exec, skew,
the notebook-pickle trap, the 0.0.0.0 gotcha, AUC hiding decay) are the most memorable parts — don't skip them, and ask students to predict before running.

**Common misconceptions to listen for**
| Misconception | Counter |
|---|---|
| "Saving the model is saving the pipeline" | Lesson 1 §6 skew demo — *whatever the model needs at inference must be inside the artifact* |
| "Pickle is just data" | Lesson 1 §5 — it's a program; checksum ≠ trust, but it catches corruption/tampering after the fact |
| "422 means my server is broken" | 4xx = client's fault, 5xx = ours; ask students to classify each failure |
| "More workers = free speed" | memory × workers; CPU-bound; Lesson 4 §9 |
| "If AUC is stable the model is fine" | Lesson 5 §7 — calibration and log-loss; ask what the *business* uses the probability for |
| "Drift alarm ⇒ retrain" | Lesson 5 playbook: is the data broken? is the change real? gate the challenger |
| "`docker run` didn't work, Docker is broken" | 0.0.0.0, `-p`, `docker logs`; Lesson 4 debugging table |

**Suggested in-class activities**
* *Pair debugging:* one student introduces a bug (wrong layer order / 127.0.0.1 / missing `COPY`); the other diagnoses using only `docker logs`/`exec`.
* *Red team:* students try to break each other's APIs with malformed payloads; compare error envelopes.
* *Alert design workshop:* given the 12-week stream, decide thresholds, windows, owners, runbooks — then run the replay and score the alert design (false alarms vs detection delay).
* *Rollback drill:* deliberately promote a bad model; time how fast the team rolls back.
* *Model-card review:* swap cards; reviewers must find one undocumented limitation.

**Auto-grading in a class setting.** Solutions notebooks are executed end-to-end and contain every check passing — use them as a reference run. The project's `pytest` suite
is the capstone's autograder; run `pytest -q -m m1 … m6` in each submission (needs no Docker).

**Environment notes.** Everything except real `docker build/run` and real cloud deployment runs on a laptop with Python 3.10+. If students can't install Docker,
Milestone 4 is still checkable (the tests lint the Dockerfile/compose/`.dockerignore`) — suggest a cloud shell or a classroom machine for the optional real build.
