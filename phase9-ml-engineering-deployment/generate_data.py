"""
generate_data.py - generate realistic datasets for Phase 9 ML Engineering & Deployment.
Uses only the Python standard library (csv, math, random, datetime) so it runs anywhere.
"""
import csv
import datetime
import math
import pathlib
import random

ROOT = pathlib.Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
DATA_DIR.mkdir(parents=True, exist_ok=True)

random.seed(42)

def generate_datasets():
    start_date = datetime.date(2018, 1, 7)
    weeks = 364  # 7 years of weekly data
    dates = [start_date + datetime.timedelta(weeks=i) for i in range(weeks)]

    # 1. Nairobi Maize Weekly
    nairobi_rows = [
        ["date", "commodity", "market", "wholesale_price", "retail_price",
         "supply_volume_tons", "rainfall_mm", "fuel_price_kes", "usd_kes_rate"]
    ]

    fuel_base = 100.0
    usd_base = 102.0
    trend_base = 38.0

    wholesale_history = []
    rainfall_history = []

    for t, d in enumerate(dates):
        d_str = d.isoformat()
        day_of_year = d.timetuple().tm_yday

        # Trend & structural shocks (e.g. 2022/23 global food/fuel surge around t=220)
        surge = 15.0 / (1.0 + math.exp(-0.08 * (t - 220)))
        trend = trend_base + (0.05 * t) + surge

        # Two seasonal harvest cycles per year
        seasonal = 5.0 * math.sin(2 * math.pi * day_of_year / 365.25) + 3.0 * math.cos(4 * math.pi * day_of_year / 365.25)

        # Macro covariates
        fuel_price = round(fuel_base + 0.25 * t + (25.0 / (1.0 + math.exp(-0.1 * (t - 210)))) + random.gauss(0, 1.2), 2)
        usd_kes = round(usd_base + 0.12 * t + (35.0 / (1.0 + math.exp(-0.08 * (t - 230)))) + random.gauss(0, 0.7), 2)

        # Rainfall in mm
        rf_mean = max(2.0, 18.0 * math.sin(2 * math.pi * (day_of_year - 40) / 365.25))
        rainfall = round(max(0.0, random.expovariate(1.0 / max(5.0, rf_mean))), 1)

        # Wholesale price
        wholesale = round(max(25.0, trend + seasonal + 0.08 * (fuel_price - 100.0) - 0.12 * rainfall + random.gauss(0, 2.0)), 2)
        retail = round(wholesale * random.uniform(1.18, 1.26), 2)
        supply_vol = round(max(150.0, 800.0 - 4.5 * wholesale + random.gauss(0, 35.0)), 1)

        wholesale_history.append(wholesale)
        rainfall_history.append(rainfall)

        nairobi_rows.append([
            d_str, "Dry White Maize", "Nairobi", wholesale, retail,
            supply_vol, rainfall, fuel_price, usd_kes
        ])

    with open(DATA_DIR / "nairobi_maize_weekly.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerows(nairobi_rows)
    print(f"Generated nairobi_maize_weekly.csv ({len(nairobi_rows)-1} rows)")

    # 2. National Market Panel
    markets = [
        ("Nairobi", 1.05),
        ("Mombasa", 1.12),
        ("Kisumu", 1.02),
        ("Nakuru", 0.94),
        ("Eldoret", 0.90)
    ]
    commodities = [
        ("Dry White Maize", 1.0, 1.0),
        ("Rosecoco Beans", 1.9, 1.15),
        ("Irish Potatoes", 0.75, 1.3),
        ("Tomatoes", 1.2, 1.8)
    ]

    panel_rows = [
        ["date", "commodity", "market", "wholesale_price", "retail_price", "supply_volume_tons"]
    ]

    for t, d in enumerate(dates[::2]):  # Bi-weekly for compact file (~3600 rows)
        d_str = d.isoformat()
        day_of_year = d.timetuple().tm_yday
        base_t = trend_base + (0.05 * t * 2) + (15.0 / (1.0 + math.exp(-0.08 * (t * 2 - 220))))
        base_s = 5.0 * math.sin(2 * math.pi * day_of_year / 365.25)

        for comm_name, c_mult, c_volat in commodities:
            for mkt_name, m_mult in markets:
                p = (base_t * c_mult * m_mult) + (base_s * c_volat)
                w_p = round(max(20.0, p + random.gauss(0, 2.5 * c_volat)), 2)
                r_p = round(w_p * random.uniform(1.16, 1.28), 2)
                vol = round(max(40.0, (600.0 * c_mult / m_mult) + random.gauss(0, 30.0)), 1)
                panel_rows.append([d_str, comm_name, mkt_name, w_p, r_p, vol])

    with open(DATA_DIR / "national_market_panel.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerows(panel_rows)
    print(f"Generated national_market_panel.csv ({len(panel_rows)-1} rows)")

    # 3. Covariates Weather & Fuel
    cov_rows = [["date", "rainfall_mm", "temperature_c", "fuel_price_kes", "usd_kes_rate"]]
    for i, r in enumerate(nairobi_rows[1:]):
        d_str = r[0]
        d = dates[i]
        day_of_year = d.timetuple().tm_yday
        rf = r[6]
        fp = r[7]
        usd = r[8]
        temp = round(21.0 + 3.0 * math.sin(2 * math.pi * (day_of_year - 20) / 365.25) + random.gauss(0, 0.9), 1)
        cov_rows.append([d_str, rf, temp, fp, usd])

    with open(DATA_DIR / "covariates_weather_fuel.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerows(cov_rows)
    print(f"Generated covariates_weather_fuel.csv ({len(cov_rows)-1} rows)")

    # 4. Production Stream Drift Dataset
    # 500 baseline samples (Batches 1-5), 500 drifted samples (Batches 6-10)
    stream_rows = [
        ["request_id", "batch_id", "is_drifted_ground_truth", "commodity", "market", "recent_price", "recent_rainfall"]
    ]

    recent_p = wholesale_history[-50:]
    recent_rf = rainfall_history[-50:]

    for req_idx in range(1000):
        batch_id = (req_idx // 100) + 1
        is_drifted = 1 if batch_id >= 6 else 0

        base_val_p = recent_p[req_idx % len(recent_p)]
        base_val_rf = recent_rf[req_idx % len(recent_rf)]

        if is_drifted:
            p = round(base_val_p * 1.38 + random.gauss(5.0, 3.0), 2)
            rf = round(max(0.0, base_val_rf * 0.25 + random.gauss(0, 1.0)), 1)
        else:
            p = round(base_val_p + random.gauss(0, 1.5), 2)
            rf = round(max(0.0, base_val_rf + random.gauss(0, 2.0)), 1)

        stream_rows.append([
            f"req_{req_idx:05d}", batch_id, is_drifted, "Dry White Maize", "Nairobi", p, rf
        ])

    with open(DATA_DIR / "production_stream_drift.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerows(stream_rows)
    print(f"Generated production_stream_drift.csv ({len(stream_rows)-1} rows)")

if __name__ == "__main__":
    generate_datasets()
