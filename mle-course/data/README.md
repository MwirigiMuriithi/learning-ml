# Datasets

All files are **synthetic** and reproducible: `python data/generate_data.py` regenerates them byte-for-byte (fixed seeds).

## `telco_churn.csv` — 5,000 customers (the running example)
| Column | Type | Meaning |
|---|---|---|
| `customer_id` | str | unique id — **never a feature** |
| `senior_citizen` | 0/1 | customer is 65+ |
| `partner`, `dependents` | Yes/No | household |
| `tenure_months` | int | months as a customer (1–72) |
| `contract` | Month-to-month / One year / Two year | |
| `internet_service` | DSL / Fiber optic / No internet | |
| `payment_method` | Electronic check / Mailed check / Bank transfer / Credit card | |
| `paperless_billing` | Yes/No | |
| `monthly_charges`, `total_charges` | float | money; **~1.5% / ~1% missing on purpose** |
| `num_support_calls` | int | support calls last quarter |
| **`churn`** | Yes/No | **target** (≈ 27% Yes) |

> Gotcha we hit while building this: the string `"None"` is read by pandas as a *missing value*. That's why the category is spelled **`No internet`**.

## `churn_production_stream.csv` — 12 weeks × 500 customers
Same columns plus **`week`** (1–12). Labels are included so you can measure performance (in real life they'd arrive weeks late).

* **Weeks 1–5** — business as usual (same distribution as `telco_churn.csv`).
* **Weeks 6–9** — a competitor launches a cheap fibre plan: more fibre customers, bigger bills, newer customers (**data/covariate drift**),
  *and* fibre customers become much more likely to leave (**concept drift**). The churn rate climbs from ~26% to ~55%.
* **Weeks 9–12** — the new normal.

## `house_prices.csv` — 2,000 houses (regression practice)
`sqft, bedrooms, bathrooms, age_years (3% missing), neighborhood, distance_to_center_km, has_garage` → target **`price_k`** (price in thousands).

## `generate_data.py`
The generator. Read `generate_customers(n, seed, drift)` to see the hidden "truth" behind the churn data — a logistic model whose coefficients
change with `drift`. That's how we *know* what drift looks like.
