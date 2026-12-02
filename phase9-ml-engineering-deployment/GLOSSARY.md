# Glossary: Machine Learning Engineering & MLOps

A clear, plain-English dictionary of the core terms in production machine learning systems, deployment, and operations.

---

### A
* **Artifact (Model Artifact)**: The compiled, serialized file bundle produced by a training run (e.g., `model.joblib`, `metadata.json`). Contains everything needed to reproduce inferences without retraining.
* **ASGI (Asynchronous Server Gateway Interface)**: The modern Python standard interface between async web servers (like Uvicorn) and web frameworks (like FastAPI). Enables non-blocking I/O for high-concurrency prediction requests.

---

### C
* **Canary Deployment**: A deployment strategy where a new model version is rolled out to a small fraction of live traffic (e.g. 5%) first, while the old champion model handles the rest. If error rates remain low, traffic is gradually shifted to 100%.
* **Champion / Challenger**: An operational pattern where the current top-performing model serving production traffic is the *Champion*. A newly trained alternative is deployed as a *Challenger* to shadow traffic and prove superiority before being promoted.
* **Concept Drift**: A change in the statistical relationship between input features $X$ and the target variable $y$ over time ($P(y|X)$ shifts). For example, historical maize prices increase due to a national currency devaluation even though rainfall and supply stayed identical.
* **Covariate Shift (Data Drift)**: A change in the distribution of input features $P(X)$ over time, while the underlying mapping $P(y|X)$ remains unchanged. For example, a sudden drought causes extreme rainfall values not present in the training set.

---

### D
* **Data Contract**: A formal, machine-enforceable specification (using tools like Pydantic) defining the exact fields, data types, value ranges, and nullable constraints that clients must provide when invoking an ML service.
* **Docker Image**: An immutable, read-only template with instructions for creating a Docker container. Built from a `Dockerfile` and composed of layered cached steps.
* **Docker Multi-Stage Build**: A container optimization technique that uses multiple `FROM` instructions in a single `Dockerfile`. Allows compiling dependencies in a temporary build environment and copying only the minimal runtime files to the final image, drastically reducing image size and attack surface.

---

### F
* **FastAPI**: A high-performance Python web framework for building REST APIs based on standard Python type hints, Pydantic validation, and Starlette.
* **Feature Store**: A centralized data architecture that stores, version controls, and serves features for both training pipelines (offline feature store) and low-latency inference services (online feature store).

---

### H
* **Health Check Probes**:
  - **Liveness Probe**: Confirms the web server process is running and responding to ping requests (`GET /health`). If it fails, the container orchestrator restarts the pod.
  - **Readiness Probe**: Confirms the model artifact is fully loaded in memory, database connections are active, and the service is prepared to process live predictions (`GET /ready`).

---

### K
* **Kolmogorov-Smirnov (KS) Test**: A non-parametric two-sample statistical test that compares the cumulative distributions of a baseline feature and live production observations. A p-value below a significance threshold (e.g. $\alpha = 0.05$) rejects the null hypothesis that the two samples come from the same distribution.

---

### M
* **MLflow Tracking**: An open-source MLOps tool for recording parameters, code versions, metrics, and artifact files when running machine learning experiments.
* **MLflow Model Registry**: A centralized collaborative hub that stores model versions, lineages, stages (`Staging`, `Production`, `Archived`), and promotion aliases (`champion`, `challenger`).
* **Model Card (`metadata.json`)**: A companion document packaged alongside a model artifact recording its training commit SHA, feature schema, training date, target variable, performance metrics, and operating bounds.

---

### N
* **Non-Root Container**: Running containerized applications as an unprivileged user (e.g. `appuser`, UID 1000) rather than `root`. Mitigates severe security exploits if the container is compromised.

---

### P
* **Population Stability Index (PSI)**: A standard metric measuring changes in the distribution of a variable over time.
  - $\text{PSI} < 0.10$: Minimal shift; distribution is stable.
  - $0.10 \le \text{PSI} < 0.20$: Moderate shift; requires monitoring.
  - $\text{PSI} \ge 0.20$: Significant drift; retrain or failover recommended.
* **Prediction Interval**: An estimated range of values $(y_{\text{lower}}, y_{\text{upper}})$ likely to contain the true realized future value with a specified confidence level (e.g. 80% or 95%). Quantifies forecast uncertainty.
* **Pydantic**: A data validation and parsing library using Python type annotations to validate payloads at runtime.

---

### R
* **Retraining Gate**: An automated rule or conditional check (e.g., "Retrain when rolling 4-week MAE increases by $>25\%$ or feature PSI exceeds $0.20$") that triggers a model retraining pipeline.

---

### T
* **Train-Serve Skew**: Any discrepancy between how a model was trained and how it operates in production. Common causes include:
  - Applying feature scaling or imputation during training, but forgetting to apply the exact same transformation object during inference.
  - Calculating lag features using future information (data leakage) that is impossible to know at inference time.
  - Discrepancies between offline SQL transformations and online API Python transformations.

---

### W
* **Walking Skeleton**: A tiny, end-to-end implementation of the system that links all architectural layers together (data ingest $\rightarrow$ pipeline $\rightarrow$ model artifact $\rightarrow$ API $\rightarrow$ Docker container $\rightarrow$ test) from Day 1, which is then progressively grown into the full capstone.
