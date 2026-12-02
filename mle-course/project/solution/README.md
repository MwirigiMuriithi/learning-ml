# ChurnGuard — reference solution

All six automated milestones pass: `PYTHONPATH=src pytest -q` → green.

Use it to **compare** with your own work *after* you've tried. Things worth studying here:
* `api.create_app(settings)` — an *application factory*, so tests can build apps with different settings
* how `Settings`, `ModelStore` and the API share one source of truth for configuration and model metadata
* `train.train` — the quality gate runs **before** anything is saved
* `tests/conftest.py` — one trained model per test session, a `make_client` factory fixture

Try it:
```bash
export PYTHONPATH=src
make train                      # trains + registers artifacts/churn/v1.0.0
CHURNGUARD_API_KEY=secret uvicorn churnguard.api:app --reload
make drift                      # exit code 1 = drift alarm
```
