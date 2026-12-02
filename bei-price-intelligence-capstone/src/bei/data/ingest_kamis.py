"""Loader for KAMIS-style exports: the Zindi agriBORA 'kamis_maize_prices*.csv' files, or any export of the
KAMIS table you obtain from its owner.

KAMIS table columns (as seen on the public site): Commodity, Classification, Grade, Sex, Market,
Wholesale, Retail, Supply Volume, County, Date. Price cells can be text like '48.89/Kg' ('-' = missing).
The Zindi files are cleaned versions whose exact columns/units I could NOT verify, so this loader is
tolerant and fails loudly with the columns it found. VERIFY units (KES/kg?) on your copy.
"""
from __future__ import annotations

import re
from pathlib import Path

import pandas as pd

from bei.data.ingest_wfp import OBS_COLUMNS, unit_to_kg

_PRICE_RE = re.compile(r"^\s*([\d,]+(?:\.\d+)?)\s*(?:/\s*(.*))?$")


def parse_price_cell(cell: object) -> tuple[float | None, str | None]:
    """'48.89/Kg' -> (48.89, 'Kg'); 48.89 -> (48.89, None); '-' -> (None, None)."""
    if cell is None or (isinstance(cell, float) and pd.isna(cell)):
        return None, None
    if isinstance(cell, (int, float)):
        return float(cell), None
    m = _PRICE_RE.match(str(cell))
    if not m:
        return None, None
    return float(m.group(1).replace(",", "")), (m.group(2) or None)


def _find(cols: list[str], *names: str) -> str | None:
    for n in names:
        for c in cols:
            if c == n:
                return c
    for n in names:
        for c in cols:
            if n in c:
                return c
    return None


def load_kamis_like(path: str | Path, default_commodity: str | None = None) -> pd.DataFrame:
    df = pd.read_csv(path, low_memory=False)
    df.columns = [c.strip().lower() for c in df.columns]
    cols = list(df.columns)
    c_date, c_market = _find(cols, "date"), _find(cols, "market")
    c_comm = _find(cols, "commodity")
    c_whole, c_retail = _find(cols, "wholesale"), _find(cols, "retail")
    if not (c_date and c_market and (c_whole or c_retail)):
        raise ValueError(f"Cannot map KAMIS-style columns. Found: {cols}. Need date, market and wholesale/retail.")
    if not c_comm and not default_commodity:
        raise ValueError("No commodity column; pass default_commodity (e.g. 'maize') for single-commodity files.")

    frames = []
    for ptype, col in (("wholesale", c_whole), ("retail", c_retail)):
        if not col:
            continue
        parsed = df[col].map(parse_price_cell)
        price = parsed.map(lambda x: x[0])
        unit = parsed.map(lambda x: x[1])
        qty = unit.map(lambda u: 1.0 if u is None else unit_to_kg(u))      # no unit text -> assume per kg
        part = pd.DataFrame({
            "date": pd.to_datetime(df[c_date], errors="coerce"),
            "market_raw": df[c_market].astype(str),
            "commodity_raw": df[c_comm].astype(str) if c_comm else default_commodity,
            "price_type": ptype,
            "price_kes_kg": price / qty,
            "unit_raw": unit.fillna("kg(assumed)").astype(str),
            "source": "kamis_like",
        })
        frames.append(part)
    out = pd.concat(frames, ignore_index=True)
    out = out.dropna(subset=["date", "price_kes_kg"])
    return out[out["price_kes_kg"] > 0].reset_index(drop=True)[OBS_COLUMNS]
