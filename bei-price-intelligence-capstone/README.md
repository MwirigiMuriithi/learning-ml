# Bei: Kenya Food Price Intelligence Platform (starter)

A forecasting service for Kenyan food prices: clean the data, backtest honestly, pick a champion with a
pre-declared rule, serve it through FastAPI with prediction intervals, and monitor drift and live error.
This is the starter repo for the Phase 9 and 10 capstone. The full plan is in
[`docs/phase-9-10-blueprint.md`](docs/phase-9-10-blueprint.md).

> **Status: starter.** Everything below was tested on **synthetic** data (22 tests). It has **not** been run on
> real Kenyan data, so no real-world accuracy claim exists yet. Results on synthetic data mean nothing.

## 60-second demo (synthetic data, no internet)

```bash
python -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
make demo                      # synthetic data -> panel -> backtest -> champion -> API on :8000
# open http://localhost:8000/docs
```

## Using real data

1. **Check the sources first:** `make gate` runs `scripts/data_gate.py`, downloads the WFP file from HDX, profiles it,
   tests NASA POWER, and writes `data/data_gate_report.md` with a GO / CONDITIONAL GO / NO-GO verdict.
2. **Monthly panel (WFP, no scraping):**
   `make panel-wfp WFP_CSV=data/raw/wfp_hdx/<date>/wfp_food_prices_ken.csv`
3. **Weekly panel (Zindi maize files, or a KAMIS export you obtained from its owner):**
   `make panel-kamis KAMIS_CSV=data/raw/zindi/kamis_maize_prices.csv`
   and set `frequency: W` in `configs/series.yaml`. **Do not scrape KAMIS**: its pages refused automated access.
4. Open `reports/commodity_mapping.csv` and `reports/series_report.csv`. Fix commodity keywords and market aliases in
   `configs/series.yaml`, re-run the panel step. Check units (the loaders convert `90 KG` bag prices to KES/kg).
5. `make train`, then `make api`.

## What the pipeline does

| Step | Code | Notes |
|---|---|---|
| Load | `data/ingest_wfp.py`, `data/ingest_kamis.py` | Unit conversion to KES/kg; KAMIS-style loader fails loudly on unknown columns |
| Clean | `data/clean.py` | Canonical names, median per period, outliers blanked and flagged, limited forward fill, series selection rule |
| Features | `features/build.py` | Origin-based, leakage-tested; target is the log-return over the horizon; optional lagged covariates |
| Backtest | `evaluation/` | Rolling-origin expanding window; same folds and rows for every model; locked final period used once |
| Models | `models/` | naive, seasonal naive, Ridge, HistGradientBoosting, Ridge+GBM average |
| Selection | `training/train.py` | Candidate must beat the best baseline rMAE by 3% at the main horizon, otherwise the baseline ships |
| Intervals | `models/intervals.py` | Split-conformal half-widths per horizon in log space (80% and 95%) |
| Artifact | `models/champion/` | `model.joblib` + `metadata.json` (version, git SHA, data hash, SHA-256, metrics, config) + `history.parquet` |
| Serve | `serving/` | FastAPI app factory, Pydantic v2 validation, request IDs, unified error body |
| Monitor | `monitoring/` | PSI/KS drift; prediction and observation logs joined into live rMAE and interval coverage |

## API

```bash
# stateless: send recent history (12+ periods)
curl -s localhost:8000/v1/predict -H 'content-type: application/json' -d '{
  "market":"Nairobi","commodity":"maize_white","price_type":"retail",
  "history":[{"period":"2023-09-01","price_kes_kg":58.0}, ...], "horizons":[1,3]}'

# stateful: the service looks up its own history
curl -s localhost:8000/v1/forecast -H 'content-type: application/json' \
  -d '{"market":"Nairobi","commodity":"maize_white","price_type":"retail"}'

# close the loop: submit the actual price when it is published, then read live performance
curl -s localhost:8000/v1/observations -H 'X-API-Key: change-me' -H 'content-type: application/json' \
  -d '{"market":"Nairobi","commodity":"maize_white","price_type":"retail","period":"2024-09-01","price_kes_kg":60.2}'
curl -s localhost:8000/v1/monitoring/performance
```

Endpoints: `GET /health/live`, `/health/ready`, `/v1/meta`, `/v1/series`, `/v1/history`, `POST /v1/predict`,
`/v1/forecast`, `/v1/observations` (API key), `GET /v1/monitoring/drift`, `/v1/monitoring/performance`, `/docs`.

## Docker

```bash
make train                       # artifact must exist before building/serving
docker compose up --build        # API on :8000; models/ and logs/ are mounted
docker compose --profile mlops up mlflow   # optional tracking UI on :5000
```

The image runs as a non-root user and has a health check. `joblib` can execute code on load, so the registry
refuses any `model.joblib` whose SHA-256 differs from `metadata.json`. Only serve artifacts you trained.

## Implemented vs still to do

| Area | State |
|---|---|
| WFP and KAMIS-style ingestion, cleaning, series selection | Done, tested on synthetic data |
| Leakage-safe features, rolling-origin backtest, locked test | Done, tested |
| Baselines, Ridge, GBM, average ensemble, conformal intervals | Done, tested |
| Champion rule, versioned artifact, hash check | Done, tested |
| FastAPI, validation, error format, monitoring loop | Done, tested |
| Docker, Compose, CI (lint, tests, image build) | Written; **Docker build not run here** (no Docker in the build environment) |
| MLflow logging | Optional `--mlflow` flag; **not run here** (mlflow not installed) |
| ETS / ARIMA / SARIMA | `models/statistical.py` helper only; add per-series backtest (Stage 6) |
| LSTM challenger | Stub (`models/lstm.py`), Stage 7 |
| Weather / fuel / FX covariates | Join code and leakage test exist; no downloaders yet (Stage 2) |
| Diebold-Mariano tests, ablations, Zindi benchmark replication | Not started (Stage 8) |
| Retrain gate on identical folds, scheduled pipeline | Config thresholds and workflow template only |
| Dashboard | Not started (React + TypeScript recommended, calls this API) |

## Known limits (read before trusting any number)

- **KAMIS** access is unresolved: request an export from its owner; the robots policy refused automated access.
- Zindi file **columns and units are unverified**; confirm they are KES/kg before use.
- The WFP file on HDX ends in **August 2024** per its page; recent months need the World Bank file or another source.
- Stateless `/v1/predict` has no covariates; a model trained with covariates gets NaN for them (median-imputed).
- Conformal intervals are calibrated per horizon on pooled backtest residuals; calibrate per commodity group next.
- PSI on a 12-period window is noisy; treat `warn` as a prompt to look, not proof of drift.
- The champion rule compares recorded metrics only; the promotion gate on identical recent folds is still to build.

## Layout

```
configs/    series.yaml (what to forecast), model.yaml (horizons, lags, rule), monitoring.yaml
scripts/    data_gate.py, make_synthetic.py
src/bei/    data/ features/ models/ evaluation/ training/ serving/ monitoring/
tests/      unit/ integration/ api/
docs/       blueprint, data inventory, model card, ADR, runbook
```
