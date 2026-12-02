#!/usr/bin/env python3
"""Generate SYNTHETIC data in the WFP Kenya CSV layout so the whole pipeline runs without internet.

Never report results from this data. It exists to test the code (and for the CI smoke test).
    python scripts/make_synthetic.py --out data/raw/synthetic/wfp_synthetic.csv
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

MARKETS = ["Nairobi", "Mombasa", "Kisumu", "Nakuru", "Eldoret", "Garissa"]
COMMODITIES = {  # raw name -> (base KES/kg, seasonal amplitude, monthly volatility)
    "Maize (white)": (55, 0.10, 0.025), "Beans (dry)": (130, 0.08, 0.025),
    "Potatoes (Irish)": (45, 0.15, 0.05), "Tomatoes": (70, 0.25, 0.09), "Kale": (40, 0.20, 0.08),
}


def make(start="2010-01-01", end="2024-08-01", seed=7, markets=MARKETS) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    dates = pd.date_range(start, end, freq="MS") + pd.Timedelta(days=14)
    common = {c: np.cumsum(rng.normal(0, 0.01, len(dates))) for c in COMMODITIES}
    rows = []
    for c, (base, amp, vol) in COMMODITIES.items():
        for m in markets:
            ar, level = 0.0, np.log(base) + rng.normal(0, 0.1)
            for i, d in enumerate(dates):
                ar = 0.7 * ar + rng.normal(0, vol)
                logp = level + common[c][i] + amp * np.sin(2 * np.pi * (d.month - 3) / 12) + ar
                if rng.random() < 0.08:
                    continue
                for ptype, mult in (("Retail", 1.0), ("Wholesale", 0.8)):
                    price = float(np.exp(logp) * mult)
                    unit = "KG"
                    if c == "Maize (white)" and ptype == "Wholesale":
                        unit, price = "90 KG", price * 90         # bag price, to exercise unit conversion
                    rows.append(dict(date=d.date(), admin1="Synthetic", admin2="Synthetic", market=m, latitude=0.0,
                                     longitude=0.0, category="synthetic", commodity=c, unit=unit,
                                     priceflag="actual", pricetype=ptype, currency="KES",
                                     price=round(price, 2), usdprice=round(price / 130, 3)))
    return pd.DataFrame(rows)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/raw/synthetic/wfp_synthetic.csv")
    ap.add_argument("--seed", type=int, default=7)
    a = ap.parse_args()
    df = make(seed=a.seed)
    hxl = pd.DataFrame([{c: f"#{c}" for c in df.columns}])
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    pd.concat([hxl, df]).to_csv(a.out, index=False)
    print(f"wrote {len(df):,} synthetic rows to {a.out} (SYNTHETIC, do not report results)")


if __name__ == "__main__":
    main()
