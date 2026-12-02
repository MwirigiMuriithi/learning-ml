# Cheat sheet 1 — Persistence & APIs (Lessons 1–2)

## Save / load
```python
import joblib
joblib.dump(pipeline, "model.joblib", compress=3)       # compress optional
pipeline = joblib.load("model.joblib")                  # ONLY files you trust!
```
| Rule | Why |
|---|---|
| Save the **whole pipeline** (preprocessing + model) | avoids training/serving skew |
| Verify SHA-256 **before** loading | integrity; pickle can run code |
| Store `metadata.json`: version, metrics, features, sha256, library versions, data hash | auditability, reproducibility |
| Versions are **immutable**; a `CURRENT` pointer/alias selects the live one | rollback = move the pointer |
| Load **once** at start-up, never per request | load ≈ many × predict time |
| Round-trip test: `np.array_equal(before, after)` | the most valuable test |

Semantic versions: **MAJOR** input schema changed · **MINOR** retrained, same I/O · **PATCH** metadata/packaging fix.

## HTTP
| Code | Meaning | | Code | Meaning |
|---|---|---|---|---|
| 200 | OK | | 405 | wrong method |
| 401/403 | auth | | 422 | validation failed |
| 404 | no such URL | | 500 | our bug |
| 400 | malformed | | 503 | can't serve now (model not loaded) |

`2xx` ok · `4xx` client's fault · `5xx` ours.

## FastAPI skeleton
```python
from contextlib import asynccontextmanager
from fastapi import FastAPI, Depends, HTTPException, Request
from pydantic import BaseModel, Field, ConfigDict
from typing import Literal

class Customer(BaseModel):
    model_config = ConfigDict(extra="forbid")            # typos become errors
    tenure_months: int = Field(ge=0, le=120)
    contract: Literal["Month-to-month", "One year", "Two year"]
    total_charges: float | None = None                   # optional

@asynccontextmanager
async def lifespan(app):
    app.state.model = joblib.load(path)                  # ONCE
    yield

app = FastAPI(lifespan=lifespan)

def get_model(request: Request):
    m = getattr(request.app.state, "model", None)
    if m is None: raise HTTPException(503, "Model is not loaded")
    return m

@app.post("/predict", response_model=Prediction)
def predict(c: Customer, model=Depends(get_model)):      # plain `def` for CPU-bound work
    ...
```
Run: `uvicorn app:app --reload` → docs at `/docs`.

| Gotcha | Fix |
|---|---|
| `TestClient(app)` doesn't run lifespan | `with TestClient(app) as client:` |
| NaN isn't valid JSON | `df.to_json(orient="records")` → `null` |
| Unknown category crashes | `OneHotEncoder(handle_unknown="ignore")` *and* a strict schema |
| `async def` + CPU-bound predict | use `def`; FastAPI runs it in a threadpool |
| Custom exception handler leaks `ctx` (non-serialisable) | build the error dict yourself |

## Test pyramid for a model API
contract (shape, status) · behavioural (risky > safe) · robustness (missing optional fields, boundaries) · unhappy paths (422, 401, 503, safe 500) · **can your tests fail?** (mutation check)
