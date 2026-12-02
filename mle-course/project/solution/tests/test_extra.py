"""Milestone 3 - YOUR OWN tests. (Reference solution: three examples.)"""
import pandas as pd
import pytest

from churnguard.features import ENGINEERED, FeatureEngineer
from churnguard.monitoring import psi_status
from conftest import RISKY

pytestmark = pytest.mark.m3


def test_probabilities_are_rounded_to_four_decimals(make_client):
    p = make_client().post("/predict", json=RISKY).json()["churn_probability"]
    assert round(p, 4) == p


def test_feature_engineer_adds_columns_without_mutating_input():
    df = pd.DataFrame({"tenure_months": [1, 40], "total_charges": [50.0, 2000.0], "internet_service": ["DSL", "No internet"],
                       "num_support_calls": [0, 5]})
    before = df.copy()
    out = FeatureEngineer().fit_transform(df)
    assert set(ENGINEERED) <= set(out.columns)
    assert df.equals(before)
    assert out["high_support"].tolist() == [0, 1] and out["has_internet"].tolist() == [1, 0]


@pytest.mark.parametrize("psi,expected", [(0.0, "stable"), (0.0999, "stable"), (0.10, "moderate"), (0.2499, "moderate"), (0.25, "major")])
def test_psi_status_boundaries(psi, expected):
    assert psi_status(psi) == expected
