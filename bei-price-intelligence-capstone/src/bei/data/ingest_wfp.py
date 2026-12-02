"""Loader for the WFP Kenya food-prices CSV from the Humanitarian Data Exchange (HDX).

Expected columns (WFP standard): date, admin1, admin2, market, latitude, longitude, category,
commodity, unit, priceflag, pricetype, currency, price, usdprice. The second row of the file holds HXL
tags (#date, #adm1+name, ...) and is dropped automatically. VERIFY the columns against your download.
"""
from __future__ import annotations

import re
from pathlib import Path

import pandas as pd

OBS_COLUMNS = ["date", "market_raw", "commodity_raw", "price_type", "price_kes_kg", "unit_raw", "source"]
_UNIT_RE = re.compile(r"^\s*(?:(\d+(?:\.\d+)?)\s*)?(kg|g)\b", re.IGNORECASE)


def unit_to_kg(unit: object) -> float | None:
    """'KG' -> 1, '90 KG' -> 90, '500 G' -> 0.5. Anything else (L, Head, Unit, Bunch...) -> None."""
    if unit is None or (isinstance(unit, float) and pd.isna(unit)):
        return None
    m = _UNIT_RE.match(str(unit))
    if not m:
        return None
    qty = float(m.group(1)) if m.group(1) else 1.0
    return qty if m.group(2).lower() == "kg" else qty / 1000.0


def load_wfp(path: str | Path, currency: str = "KES") -> pd.DataFrame:
    df = pd.read_csv(path, low_memory=False)
    if len(df) and str(df.iloc[0, 0]).startswith("#"):
        df = df.iloc[1:].copy()
    df.columns = [c.strip().lower() for c in df.columns]
    missing = {"date", "market", "commodity", "unit", "pricetype", "price"} - set(df.columns)
    if missing:
        raise ValueError(f"WFP file is missing columns {sorted(missing)}; found {list(df.columns)}")
    if "currency" in df.columns:
        df = df[df["currency"].astype(str).str.upper() == currency]
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df["price"] = pd.to_numeric(df["price"], errors="coerce")
    df["price_type"] = df["pricetype"].astype(str).str.strip().str.lower()
    df = df[df["price_type"].isin(["retail", "wholesale"])].dropna(subset=["date", "price"])
    qty = df["unit"].map(unit_to_kg)
    df = df.assign(price_kes_kg=df["price"] / qty).dropna(subset=["price_kes_kg"])
    out = pd.DataFrame({
        "date": df["date"], "market_raw": df["market"].astype(str), "commodity_raw": df["commodity"].astype(str),
        "price_type": df["price_type"], "price_kes_kg": df["price_kes_kg"], "unit_raw": df["unit"].astype(str),
        "source": "wfp",
    })
    return out.reset_index(drop=True)[OBS_COLUMNS]
