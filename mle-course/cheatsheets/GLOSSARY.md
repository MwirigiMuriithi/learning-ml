# Glossary

| Term | Meaning |
|---|---|
| **Alias (registry)** | A movable label (e.g. `champion`) pointing at an immutable model version |
| **API** | A contract for how programs talk to each other (here: HTTP + JSON) |
| **Artifact** | A file produced by a pipeline: model, metadata, plots |
| **Batch inference** | Scoring many rows on a schedule rather than one at a time on request |
| **Blue/green** | Run old and new versions side by side; switch all traffic at once; switch back to roll back |
| **Calibration** | Whether predicted probabilities match observed frequencies (a "70%" group should churn ~70% of the time) |
| **Canary** | Send a small share of traffic to a new version first |
| **Champion / challenger** | The model in production / the candidate that may replace it |
| **Checksum (SHA-256)** | A fingerprint of a file; changes if any byte changes |
| **CI / CD / CT** | Continuous Integration / Delivery(Deployment) / Training |
| **Cold start** | Delay when a new container must start and load the model before serving |
| **Concept drift** | The relationship P(y\|X) changes — same inputs now mean different outcomes |
| **Container** | A running, isolated instance of an image |
| **Covariate shift / data drift** | The input distribution P(X) changes |
| **Data leakage** | Information from outside the training data (e.g. test labels) influences training, inflating evaluation |
| **Dockerfile** | The recipe for building an image |
| **Endpoint** | A URL + method that does something (`POST /predict`) |
| **Experiment (MLflow)** | A named group of runs |
| **FastAPI** | A Python web framework that uses type hints for validation and docs |
| **Health check** | An endpoint/command that says whether the service can serve |
| **Image** | The built, read-only package a container runs from |
| **Inference** | Using a trained model to make predictions |
| **JSON** | Text format for structured data: objects, arrays, strings, numbers, booleans, null |
| **KS statistic** | Largest gap between two empirical CDFs; a distribution-shift measure |
| **Label shift** | The base rate P(y) changes |
| **Layer (Docker)** | A cached filesystem step produced by one Dockerfile instruction |
| **Lifespan (FastAPI)** | Start-up/shut-down hooks; where the model is loaded once |
| **MLOps** | Practices for reliably building, deploying and operating ML systems |
| **Model card** | A one-page document describing a model's purpose, data, performance, limits and monitoring |
| **Model decay / drift** | Degradation of a deployed model's performance over time |
| **Model registry** | A catalogue of model versions with lineage, aliases and metadata |
| **Pickle / joblib** | Python object serialization; **never load untrusted files** |
| **Pipeline (sklearn)** | One object chaining preprocessing and a model |
| **PSI** | Population Stability Index: Σ(cur−ref)·ln(cur/ref) over bins |
| **Pydantic** | Library for data validation via type-annotated classes |
| **Quality gate** | An automated check that blocks a model/change that doesn't meet a bar |
| **Registry (container)** | A server storing images (Docker Hub, GHCR, ECR, Artifact Registry…) |
| **REST** | Conventions for HTTP APIs: nouns as URLs, verbs as methods, stateless |
| **Run (MLflow)** | One execution of training, with params, metrics, artifacts |
| **Semantic versioning** | MAJOR.MINOR.PATCH — breaking / compatible / fix |
| **Serialization** | Converting an in-memory object to bytes (and back) |
| **Shadow deployment** | New model scores live traffic but its output is only logged |
| **Status code** | 3-digit result of an HTTP request (2xx ok, 4xx client error, 5xx server error) |
| **Training/serving skew** | Training and production use different preprocessing or data, silently breaking the model |
| **Twelve-factor app** | Principles for deployable apps; e.g. config in environment variables |
| **Uvicorn** | The ASGI server that runs FastAPI apps |
| **Validation** | Rejecting bad input early with a clear error |
| **Worker** | A server process; each holds its own copy of the model |
