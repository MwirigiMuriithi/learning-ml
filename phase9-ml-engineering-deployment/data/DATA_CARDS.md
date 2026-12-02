# Data Cards: Phase 9 Datasets

This directory contains clean, time-indexed agricultural commodity price and macro covariate datasets used throughout the **Phase 9: Machine Learning Engineering & Deployment** tutorials.

---

### 1. `nairobi_maize_weekly.csv`
* **Purpose**: Primary dataset for the "Walking Skeleton" forecasting service.
* **Frequency**: Weekly (Sunday frequency), spanning 2018-01-07 to 2024-12-29 (364 observations).
* **Target Variables**:
  - `wholesale_price`: Wholesale price (KES per kg) in Nairobi markets.
  - `retail_price`: Retail consumer price (KES per kg).
* **Predictor Columns**:
  - `supply_volume_tons`: Estimated weekly market arrivals.
  - `rainfall_mm`: Total weekly precipitation in source agricultural basins (Rift Valley / Western).
  - `fuel_price_kes`: National diesel benchmark price (EPRA monthly cycle interpolated to weekly).
  - `usd_kes_rate`: USD/KES exchange rate (affecting fertilizer, fuel, and transport inputs).

---

### 2. `national_market_panel.csv`
* **Purpose**: Used for multi-series batch pipelines and multi-market API routing.
* **Dimensions**: 5 major urban markets × 4 agricultural commodities.
  - **Markets**: `Nairobi`, `Mombasa`, `Kisumu`, `Nakuru`, `Eldoret`.
  - **Commodities**: `Dry White Maize`, `Rosecoco Beans`, `Irish Potatoes`, `Tomatoes`.
* **Observations**: 3,640 rows.
* **Fields**: `date`, `commodity`, `market`, `wholesale_price`, `retail_price`, `supply_volume_tons`.

---

### 3. `covariates_weather_fuel.csv`
* **Purpose**: Simulates an external exogenous feature store (weather station data + central bank macro data).
* **Fields**: `date`, `rainfall_mm`, `temperature_c`, `fuel_price_kes`, `usd_kes_rate`.

---

### 4. `production_stream_drift.csv`
* **Purpose**: Simulates 1,000 live production API inference requests to practice statistical drift detection (PSI & KS-test).
* **Structure**:
  - `batch_id` 1 to 5: Baseline distribution matching training history (normal operating regime).
  - `batch_id` 6 to 10: Injected covariate & concept drift (+38% price shock, -75% drought rainfall shock).
  - `is_drifted_ground_truth`: 0 for normal, 1 for drifted.
