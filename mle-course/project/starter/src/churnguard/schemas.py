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
    # TODO (Milestone 2): write the model_config and the fields listed in the docstring (see Lesson 2, schemas.py).
    pass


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
