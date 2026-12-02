"""
generate_data.py - builds every dataset used in the course.

Why synthetic data?
-------------------
Real data is messy, private, and hard to share. Synthetic data lets us:
  * control the "truth" (so we KNOW when a model is right or wrong),
  * inject realistic mess (missing values),
  * create DRIFT on purpose, so we can learn to detect it in Lesson 5.

Run it yourself any time:
    python data/generate_data.py

Everything is seeded, so you will always get the same files.
"""
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent


# --------------------------------------------------------------------------
# 1. Telecom customer churn  (classification)  -- our running example
# --------------------------------------------------------------------------
def generate_customers(n: int, seed: int, drift: float = 0.0) -> pd.DataFrame:
    """Generate `n` telecom customers.

    drift in [0, 1] controls how far the world has moved away from "normal":
      * covariate drift : more fibre customers, higher bills, newer customers
      * concept drift   : the RELATIONSHIP between features and churn changes
                          (a competitor arrives: fibre customers now leave much more)
    """
    rng = np.random.default_rng(seed)

    # --- who are the customers? (covariates) ---
    senior = rng.binomial(1, 0.16, n)
    partner = rng.binomial(1, 0.48, n)
    dependents = rng.binomial(1, 0.30 - 0.10 * senior, n)

    # new customers flood in when drift > 0  -> shorter tenure
    tenure_scale = 30 * (1 - 0.45 * drift)
    tenure = np.clip(rng.exponential(tenure_scale, n).round() + 1, 1, 72).astype(int)

    # longer-tenure customers tend to be on longer contracts
    p_two = np.clip(0.05 + tenure / 120, 0, 0.6)
    p_one = np.clip(0.15 + tenure / 300, 0, 0.35)
    u = rng.random(n)
    contract = np.where(
        u < p_two, "Two year", np.where(u < p_two + p_one, "One year", "Month-to-month")
    )

    fibre_share = 0.42 + 0.25 * drift
    dsl_share = 0.36 - 0.12 * drift
    v = rng.random(n)
    internet = np.where(
        v < fibre_share, "Fiber optic", np.where(v < fibre_share + dsl_share, "DSL", "No internet")
    )

    payment = rng.choice(
        ["Electronic check", "Mailed check", "Bank transfer", "Credit card"],
        n,
        p=[0.34, 0.20, 0.23, 0.23],
    )
    paperless = rng.binomial(1, 0.58, n)

    base = np.select([internet == "No internet", internet == "DSL"], [22, 48], default=82)
    monthly = np.clip(base + rng.normal(0, 9, n) + 10 * drift, 18, 125).round(2)
    total = (monthly * tenure * rng.normal(1.0, 0.03, n)).round(2)
    support_calls = rng.poisson(0.9 + 0.7 * (internet == "Fiber optic") + 0.6 * drift, n)

    # --- who actually churns? (the hidden "truth") ---
    fibre_effect = 0.55 + 0.9 * drift          # concept drift: competitor targets fibre
    contract_effect = np.where(
        contract == "Month-to-month",
        1.0 - 0.3 * drift,
        np.where(contract == "Two year", -1.0, -0.4),
    )
    logit = (
        -1.35
        + contract_effect
        - 0.03 * tenure
        + 0.011 * (monthly - 65)
        + 0.32 * support_calls
        + fibre_effect * (internet == "Fiber optic")
        + 0.40 * (payment == "Electronic check")
        + 0.25 * senior
        - 0.30 * partner
        - 0.20 * dependents
        + 0.15 * paperless
    )
    p = 1 / (1 + np.exp(-logit))
    churn = rng.binomial(1, p)

    df = pd.DataFrame(
        {
            "customer_id": [f"C-{seed}-{i:05d}" for i in range(n)],
            "senior_citizen": senior,
            "partner": np.where(partner == 1, "Yes", "No"),
            "dependents": np.where(dependents == 1, "Yes", "No"),
            "tenure_months": tenure,
            "contract": contract,
            "internet_service": internet,
            "payment_method": payment,
            "paperless_billing": np.where(paperless == 1, "Yes", "No"),
            "monthly_charges": monthly,
            "total_charges": total,
            "num_support_calls": support_calls,
            "churn": np.where(churn == 1, "Yes", "No"),
        }
    )

    # --- realistic mess: a few missing values ---
    miss_m = rng.random(n) < 0.015
    miss_t = rng.random(n) < 0.010
    df.loc[miss_m, "monthly_charges"] = np.nan
    df.loc[miss_t, "total_charges"] = np.nan
    return df


def make_churn_main() -> pd.DataFrame:
    return generate_customers(5000, seed=42, drift=0.0)


def make_production_stream(weeks: int = 12, per_week: int = 500) -> pd.DataFrame:
    """12 weeks of 'production' traffic. Drift starts in week 6 and ramps up."""
    frames = []
    for w in range(1, weeks + 1):
        strength = float(np.clip((w - 5) / 4, 0, 1))      # 0 until wk5, 1.0 at wk9+
        wk = generate_customers(per_week, seed=1000 + w, drift=strength)
        wk.insert(1, "week", w)
        frames.append(wk)
    return pd.concat(frames, ignore_index=True)


# --------------------------------------------------------------------------
# 2. House prices  (regression)  -- used for practice exercises
# --------------------------------------------------------------------------
def make_house_prices(n: int = 2000, seed: int = 7) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    sqft = np.clip(rng.normal(1800, 600, n), 500, 5000).round()
    bedrooms = np.clip((sqft / 650 + rng.normal(0, 0.7, n)).round(), 1, 7).astype(int)
    bathrooms = np.clip((bedrooms * 0.6 + rng.normal(0.4, 0.5, n)).round(1), 1, 5)
    age = np.clip(rng.exponential(25, n).round(), 0, 100)
    hood = rng.choice(["Downtown", "Riverside", "Hillcrest", "Suburbia"], n, p=[0.2, 0.25, 0.15, 0.4])
    dist = np.clip(rng.gamma(3, 4, n), 0.5, 45).round(1)
    garage = rng.binomial(1, 0.6, n)
    mult = (
        pd.Series(hood)
        .map({"Downtown": 1.25, "Riverside": 1.10, "Hillcrest": 1.35, "Suburbia": 0.90})
        .values
    )
    price = (
        (55 + 0.105 * sqft + 9 * bedrooms + 12 * bathrooms - 0.55 * age - 1.8 * dist + 14 * garage)
        * mult
        + rng.normal(0, 18, n)
    )
    df = pd.DataFrame(
        {
            "sqft": sqft,
            "bedrooms": bedrooms,
            "bathrooms": bathrooms,
            "age_years": age,
            "neighborhood": hood,
            "distance_to_center_km": dist,
            "has_garage": np.where(garage == 1, "Yes", "No"),
            "price_k": price.round(1),  # price in thousands
        }
    )
    df.loc[rng.random(n) < 0.03, "age_years"] = np.nan
    return df


if __name__ == "__main__":
    make_churn_main().to_csv(HERE / "telco_churn.csv", index=False)
    make_production_stream().to_csv(HERE / "churn_production_stream.csv", index=False)
    make_house_prices().to_csv(HERE / "house_prices.csv", index=False)
    for f in sorted(HERE.glob("*.csv")):
        print(f"{f.name:32s} {len(pd.read_csv(f)):>6,} rows")
