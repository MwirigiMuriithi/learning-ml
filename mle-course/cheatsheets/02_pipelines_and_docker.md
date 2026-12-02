# Cheat sheet 2 — Pipelines & Docker (Lessons 3–4)

## sklearn pipeline
```python
prep = ColumnTransformer([
    ("num", Pipeline([("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler())]), num_cols),
    ("cat", Pipeline([("impute", SimpleImputer(strategy="most_frequent")),
                      ("onehot", OneHotEncoder(handle_unknown="ignore"))]), cat_cols),
])
pipe = Pipeline([("features", FeatureEngineer()), ("prep", prep), ("model", LogisticRegression(max_iter=1000))])
```
| Rule | Why |
|---|---|
| Everything learned lives **inside** the pipeline | no leakage in CV; no skew in prod |
| Custom transformer: `__init__` only stores params; `fit` returns `self`; `transform` returns a **new** object | `clone`, grid search, pickling |
| Custom classes live in an **importable package**, not a notebook | else: `Can't get attribute … on <module '__main__'>` |
| Validate data first: columns, ranges, categories, missing %, duplicates, target | fail early and loudly |
| Seed everything; quality gate before saving | reproducible, safe |
| Champion/challenger: same recent holdout; promote only if clearly better; keep rollback | no blind auto-deploys |

Cron: `min hour day-of-month month day-of-week` · `0 2 * * 1` Mon 02:00 · `*/15 * * * *` every 15 min · `30 6 * * 1-5` weekdays 06:30 · (CI cron is **UTC**).

## Docker
```dockerfile
FROM python:3.12-slim                       # pinned tag; match training Python
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
WORKDIR /app
COPY requirements.txt .                     # deps FIRST (cache)
RUN pip install --no-cache-dir -r requirements.txt
COPY . .                                    # code & model LAST
RUN useradd --create-home --uid 10001 app
USER app                                    # non-root
EXPOSE 8000
HEALTHCHECK CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=2)"
CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8000"]     # exec form; 0.0.0.0!
```
| Command | Does |
|---|---|
| `docker build -t name:1.0.0 .` | build |
| `docker run --rm -p 8000:8000 -e KEY=val name:1.0.0` | run, publish port, set env |
| `docker run -d --name n …` / `docker logs -f n` / `docker exec -it n sh` | background / logs / shell |
| `docker ps` · `docker stop n` · `docker rm -f n` | list / stop / remove |
| `docker compose up --build` / `down` | multi-container |
| `docker build --platform linux/amd64 …` | ARM Mac → x86 cloud |

**Debug table:** refused → `0.0.0.0` + `-p` · exits → `docker logs` · file not found → `COPY`/`.dockerignore`/`MODEL_DIR` · `ModuleNotFoundError` → package not in image / `PYTHONPATH` · permission → non-root + write path · unhealthy → `/health` 503.

**Layer caching:** one changed layer rebuilds *everything below it* → order by change frequency.
**Config:** env vars + typed settings (`pydantic-settings`); secrets injected at runtime, never `ENV`; fail fast on bad config.
**Capacity:** per-worker rps = 1000/latency_ms × headroom(≈0.7); workers = ⌈target/rps⌉; RAM = workers × model + overhead.
**Cloud:** registry → platform → HTTPS; immutable tags (never `:latest`); health check; min/max replicas; secrets manager; budget alert; rollback = redeploy old tag.
