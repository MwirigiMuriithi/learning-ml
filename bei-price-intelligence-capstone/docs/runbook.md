# Runbook

## Deploy
1. `make train` (or pull the approved artifact into `models/champion/`).
2. `docker compose up --build -d`; check `GET /health/ready` shows the expected `model_version`.

## Weekly routine
1. Refresh data, rebuild the panel (`make panel-wfp` / `make panel-kamis`).
2. `make monitor` and read `reports/monitoring.json`.
3. Retrain if: drift `alert` on two or more commodities, or live rMAE above 1.0 for 4 weeks, or monthly schedule.
4. Compare the new artifact with the champion before replacing it (gate is still manual in the starter).

## Roll back
`models/archive/<version>/` holds previous champions. Copy one back to `models/champion/` and restart the API.

## Incident: wrong forecasts
Check `/v1/monitoring/drift`, the data freshness of `history.parquet`, and the unit conversion of the latest load.
