import pandas as pd
import pytest

from churnguard.data import DataValidationError, load_data, validate_frame
from conftest import DATA

pytestmark = pytest.mark.m1


@pytest.fixture
def df():
    return pd.read_csv(DATA)


def test_clean_data_has_no_problems(df):
    assert validate_frame(df) == []


def test_empty_frame():
    assert validate_frame(pd.DataFrame()) == ["dataframe is empty"]


def test_missing_columns_are_reported(df):
    problems = validate_frame(df.drop(columns=["contract", "partner"]))
    assert any("missing columns" in p and "contract" in p and "partner" in p for p in problems)


def test_unexpected_category(df):
    df.loc[:5, "contract"] = "Weekly"
    assert any("contract" in p and "unexpected" in p for p in validate_frame(df))


def test_out_of_range_numbers(df):
    df.loc[:10, "tenure_months"] = -3
    assert any("tenure_months" in p and "outside" in p for p in validate_frame(df))


def test_non_numeric_values(df):
    df["monthly_charges"] = df["monthly_charges"].astype(object)
    df.loc[0, "monthly_charges"] = "free"
    assert any("monthly_charges" in p and "non-numeric" in p for p in validate_frame(df))


def test_too_many_missing(df):
    df.loc[:700, "monthly_charges"] = float("nan")          # ~14% missing
    assert any("monthly_charges" in p and "missing" in p for p in validate_frame(df))


def test_duplicate_ids(df):
    df["customer_id"] = "C-1"
    assert any("duplicate" in p for p in validate_frame(df))


def test_target_checks(df):
    assert any("target" in p for p in validate_frame(df.drop(columns=["churn"])))
    df.loc[0, "churn"] = "Maybe"
    assert any("target" in p for p in validate_frame(df))
    assert validate_frame(df.drop(columns=["churn"]), require_target=False) == []


def test_all_problems_reported_together(df):
    df.loc[:5, "contract"] = "Weekly"
    df.loc[:10, "tenure_months"] = -3
    df = df.drop(columns=["payment_method"])
    assert len(validate_frame(df)) >= 3


def test_load_data_raises_with_details(tmp_path, df):
    df.loc[:5, "contract"] = "Weekly"
    bad = tmp_path / "bad.csv"
    df.to_csv(bad, index=False)
    with pytest.raises(DataValidationError, match="contract"):
        load_data(bad)
