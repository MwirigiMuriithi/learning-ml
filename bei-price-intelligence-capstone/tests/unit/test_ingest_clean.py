import pandas as pd
import pytest

from bei.data.clean import build_panel, canonical_commodity, canonical_market
from bei.data.ingest_kamis import load_kamis_like, parse_price_cell
from bei.data.ingest_wfp import load_wfp, unit_to_kg


def test_unit_parsing():
    assert unit_to_kg("KG") == 1 and unit_to_kg("90 KG") == 90 and unit_to_kg("500 G") == 0.5
    assert unit_to_kg("Head") is None and unit_to_kg("L") is None and unit_to_kg(None) is None


def test_parse_price_cell():
    assert parse_price_cell("48.89/Kg") == (48.89, "Kg")
    assert parse_price_cell("1,200/90kg Bag") == (1200.0, "90kg Bag")
    assert parse_price_cell("-") == (None, None)
    assert parse_price_cell(52.5) == (52.5, None)


def test_load_wfp_drops_hxl_row_and_converts_bag_prices(synthetic_csv):
    obs = load_wfp(synthetic_csv)
    assert not obs["date"].isna().any()
    maize = obs[(obs["commodity_raw"] == "Maize (white)")]
    ratio = maize[maize["price_type"] == "wholesale"]["price_kes_kg"].median() / maize[maize["price_type"] == "retail"]["price_kes_kg"].median()
    assert 0.6 < ratio < 1.0            # bag price was divided by 90, so wholesale is below retail, not 90x above


def test_load_kamis_like_text_prices(tmp_path):
    p = tmp_path / "k.csv"
    pd.DataFrame({"Commodity": ["Dry Maize"] * 3, "Market": ["Wakulima"] * 3, "Wholesale": ["48.5/Kg", "-", "4500/90kg Bag"],
                  "Retail": ["60/Kg", "61/Kg", "62/Kg"], "Date": ["2025-01-06", "2025-01-13", "2025-01-20"]}).to_csv(p, index=False)
    obs = load_kamis_like(p)
    assert set(obs["price_type"]) == {"wholesale", "retail"}
    assert len(obs) == 5 and abs(obs[obs["price_type"] == "wholesale"]["price_kes_kg"].max() - 50.0) < 1e-9


def test_kamis_loader_fails_loudly_on_unknown_columns(tmp_path):
    p = tmp_path / "bad.csv"
    pd.DataFrame({"x": [1], "y": [2]}).to_csv(p, index=False)
    with pytest.raises(ValueError, match="Cannot map"):
        load_kamis_like(p, "maize")


def test_name_mapping(cfg):
    assert canonical_commodity("Maize (white)", cfg) == "maize_white"
    assert canonical_commodity("Maize flour", cfg) is None
    assert canonical_commodity("Potatoes (sweet)", cfg) is None
    assert canonical_market("Wakulima", cfg) == "Nairobi"
    assert canonical_market("some market", cfg) == "Some Market"


def test_panel_blanks_outliers_and_drops_short_series(synthetic_csv, cfg):
    obs = load_wfp(synthetic_csv)
    spike = obs[(obs["market_raw"] == "Nairobi") & (obs["commodity_raw"] == "Tomatoes") & (obs["price_type"] == "retail")].iloc[60:61].copy()
    obs2 = obs.copy()
    obs2.loc[spike.index, "price_kes_kg"] *= 10
    short = obs[obs["commodity_raw"] == "Kale"].head(40).copy()
    short["market_raw"] = "Tiny Market"
    panel, report, _ = build_panel(pd.concat([obs2, short], ignore_index=True), cfg)
    assert (panel["quality_flag"] == "outlier").any()
    assert "Tiny Market" not in set(panel["market"])
    assert not report[report["market"] == "Tiny Market"]["kept"].any()
