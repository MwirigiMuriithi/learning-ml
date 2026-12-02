"""Request / response schemas = the API contract (Lesson 2)."""
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

YesNo = Literal["Yes", "No"]
MAX_BATCH = 500


class CustomerFeatures(BaseModel):
    """One customer. Field names and allowed values mirror the training data.

    Requirements (all enforced by tests):
      * unknown/extra fields are REJECTED
      * senior_citizen: 0 or 1                          partner, dependents, paperless_billing: "Yes"/"No"
      * tenure_months: int 0..120                       contract: "Month-to-month" | "One year" | "Two year"
      * internet_service: "DSL" | "Fiber optic" | "No internet"
      * payment_method: "Electronic check" | "Mailed check" | "Bank transfer" | "Credit card"
      * monthly_charges: float 0..1000, OPTIONAL (may be None/missing - the pipeline imputes it)
      * total_charges:   float >= 0,    OPTIONAL
      * num_support_calls: int 0..100
    """
    model_config = ConfigDict(
        extra="forbid",
        json_schema_extra={
            "examples": [{
                "senior_citizen": 0, "partner": "No", "dependents": "No", "tenure_months": 3,
                "contract": "Month-to-month", "internet_service": "Fiber optic",
                "payment_method": "Electronic check", "paperless_billing": "Yes",
                "monthly_charges": 89.5, "total_charges": 268.5, "num_support_calls": 4,
            }]
        },
    )

    senior_citizen: Literal[0, 1]
    partner: YesNo
    dependents: YesNo
    tenure_months: int = Field(ge=0, le=120)
    contract: Literal["Month-to-month", "One year", "Two year"]
    internet_service: Literal["DSL", "Fiber optic", "No internet"]
    payment_method: Literal["Electronic check", "Mailed check", "Bank transfer", "Credit card"]
    paperless_billing: YesNo
    monthly_charges: float | None = Field(default=None, ge=0, le=1000)
    total_charges: float | None = Field(default=None, ge=0)
    num_support_calls: int = Field(ge=0, le=100)


class BatchRequest(BaseModel):
    customers: list[CustomerFeatures] = Field(min_length=1, max_length=MAX_BATCH)


class PredictionResponse(BaseModel):
    churn_probability: float = Field(ge=0, le=1)
    churn_prediction: Literal["Yes", "No"]
    risk_band: Literal["low", "medium", "high"]
    threshold: float
    model_name: str
    model_version: str


class BatchResponse(BaseModel):
    count: int
    predictions: list[PredictionResponse]
