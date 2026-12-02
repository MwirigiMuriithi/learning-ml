# Model card (complete after Stage 8)

- **Intended use:** short-term (1 to 6 month / 1 to 8 week) price forecasts with intervals for planning and monitoring.
- **Not for:** guaranteeing prices, financial advice, markets/commodities outside the supported series.
- **Data:** see `data_inventory.md` and the data card.
- **Training and evaluation periods:** from `metadata.json` (`train_window`, `locked_test_after`).
- **Metrics:** rMAE, WAPE by horizon (from `metadata.json`), by commodity (`reports/backtest_by_commodity.csv`).
- **Intervals:** split conformal in log space; report empirical coverage on the backtest.
- **Known failure modes:** supply shocks, policy changes, extreme weather, data outages, sparsely reported markets.
- **Update policy:** see `runbook.md`.
