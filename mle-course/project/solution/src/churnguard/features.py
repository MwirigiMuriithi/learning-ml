"""Custom transformer (Lesson 3) - provided complete."""
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

ENGINEERED = ["is_new_customer", "avg_monthly_spend", "has_internet", "high_support"]


class FeatureEngineer(BaseEstimator, TransformerMixin):
    def __init__(self, new_customer_months: int = 6, high_support_calls: int = 3):
        self.new_customer_months = new_customer_months
        self.high_support_calls = high_support_calls

    def fit(self, X: pd.DataFrame, y=None):
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        X = X.copy()
        months = X["tenure_months"].clip(lower=1)
        X["is_new_customer"] = (X["tenure_months"] <= self.new_customer_months).astype(int)
        X["avg_monthly_spend"] = X["total_charges"] / months
        X["has_internet"] = (X["internet_service"] != "No internet").astype(int)
        X["high_support"] = (X["num_support_calls"] >= self.high_support_calls).astype(int)
        return X
