"""CLI: raw file -> cleaned weekly/monthly panel (parquet) + series report.

    python -m bei.data.build_panel --source wfp --input data/raw/wfp_food_prices_ken.csv
    python -m bei.data.build_panel --source kamis --input data/raw/zindi/kamis_maize_prices.csv --commodity maize
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from bei.config import load_config
from bei.data.clean import build_panel
from bei.data.ingest_kamis import load_kamis_like
from bei.data.ingest_wfp import load_wfp


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", choices=["wfp", "kamis"], required=True)
    ap.add_argument("--input", nargs="+", required=True)
    ap.add_argument("--commodity", help="default commodity name for single-commodity files")
    ap.add_argument("--frequency", choices=["M", "W"], help="override configs/series.yaml")
    ap.add_argument("--out", default="data/processed/panel.parquet")
    ap.add_argument("--reports", default="reports")
    a = ap.parse_args(argv)

    cfg = load_config(a.frequency)
    frames = [load_wfp(p) if a.source == "wfp" else load_kamis_like(p, a.commodity) for p in a.input]
    obs = pd.concat(frames, ignore_index=True)
    print(f"loaded {len(obs):,} observations, {obs['date'].min().date()} to {obs['date'].max().date()}")

    panel, report, mapping = build_panel(obs, cfg)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.reports).mkdir(parents=True, exist_ok=True)
    panel.to_parquet(a.out, index=False)
    report.to_csv(Path(a.reports) / "series_report.csv", index=False)
    mapping.to_csv(Path(a.reports) / "commodity_mapping.csv", index=False)
    n_keep = int(report["kept"].sum())
    print(f"series kept: {n_keep}/{len(report)}  -> {a.out}")
    print(f"panel: {panel['period'].min().date()} to {panel['period'].max().date()}, "
          f"{panel.groupby(['market','commodity','price_type']).ngroups} series, freq={cfg.frequency}")
    print(f"mapping and series reports in {a.reports}/ (check commodity_mapping.csv for unmapped/mixed names)")


if __name__ == "__main__":
    main()
