"""Request / response schemas for the churn API.  These ARE the API contract."""
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

YesNo = Literal["Yes", "No"]

# Columns that must be numeric when we build the DataFrame for the model
NUMERIC_COLUMNS = ["senior_citizen", "tenure_months", "monthly_charges", "total_charges", "num_support_calls"]


class CustomerFeatures(BaseModel):
    """One customer. Field names and allowed values mirror the training data."""

    # extra="forbid": reject typos like "tenure_month" instead of silently ignoring them
    model_config = ConfigDict(
        extra="forbid",
        json_schema_extra={
            "examples": [
                {
                    "senior_citizen": 0,
                    "partner": "No",
                    "dependents": "No",
                    "tenure_months": 3,
                    "contract": "Month-to-month",
                    "internet_service": "Fiber optic",
                    "payment_method": "Electronic check",
                    "paperless_billing": "Yes",
                    "monthly_charges": 89.5,
                    "total_charges": 268.5,
                    "num_support_calls": 4,
                }
            ]
        },
    )

    senior_citizen: Literal[0, 1] = Field(description="1 if the customer is 65+, else 0")
    partner: YesNo
    dependents: YesNo
    tenure_months: int = Field(ge=0, le=120, description="Months as a customer")
    contract: Literal["Month-to-month", "One year", "Two year"]
    internet_service: Literal["DSL", "Fiber optic", "No internet"]
    payment_method: Literal["Electronic check", "Mailed check", "Bank transfer", "Credit card"]
    paperless_billing: YesNo
    monthly_charges: float | None = Field(default=None, ge=0, le=1000, description="Current monthly bill; may be missing")
    total_charges: float | None = Field(default=None, ge=0, description="Lifetime bill; may be missing")
    num_support_calls: int = Field(ge=0, le=100, description="Support calls in the last quarter")


class BatchRequest(BaseModel):
    customers: list[CustomerFeatures] = Field(min_length=1, max_length=1000)


class PredictionResponse(BaseModel):
    churn_probability: float = Field(ge=0, le=1, description="P(customer churns)")
    churn_prediction: Literal["Yes", "No"]
    risk_band: Literal["low", "medium", "high"]
    threshold: float = Field(description="Probability cut-off used for churn_prediction")
    model_name: str
    model_version: str


class BatchResponse(BaseModel):
    count: int
    predictions: list[PredictionResponse]
