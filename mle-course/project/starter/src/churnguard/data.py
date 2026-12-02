"""Loading and validating data (Lesson 3)."""
import pandas as pd

RAW_NUMERIC = ["senior_citizen", "tenure_months", "monthly_charges", "total_charges", "num_support_calls"]
RAW_CATEGORICAL = ["partner", "dependents", "contract", "internet_service", "payment_method", "paperless_billing"]
RAW_FEATURES = RAW_NUMERIC + RAW_CATEGORICAL
TARGET = "churn"

ALLOWED_VALUES = {
    "partner": {"Yes", "No"},
    "dependents": {"Yes", "No"},
    "contract": {"Month-to-month", "One year", "Two year"},
    "internet_service": {"DSL", "Fiber optic", "No internet"},
    "payment_method": {"Electronic check", "Mailed check", "Bank transfer", "Credit card"},
    "paperless_billing": {"Yes", "No"},
}
NUMERIC_RANGES = {
    "senior_citizen": (0, 1),
    "tenure_months": (0, 120),
    "monthly_charges": (0, 1000),
    "total_charges": (0, 1_000_000),
    "num_support_calls": (0, 100),
}


class DataValidationError(ValueError):
    """Raised when a dataset fails validation; the message lists EVERY problem."""


def validate_frame(df: pd.DataFrame, require_target: bool = True, max_missing_frac: float = 0.10) -> list[str]:
    """Return a list of human-readable problems (an empty list means the data is fine).

    Must detect (each as its own message):
      * empty dataframe                                  -> ["dataframe is empty"] (return immediately)
      * missing feature columns                          -> message containing "missing columns"
      * a feature with more than `max_missing_frac` NaN  -> message containing the column name and "missing"
      * categorical values outside ALLOWED_VALUES        -> message containing the column and "unexpected"
      * numeric values outside NUMERIC_RANGES            -> message containing the column and "outside"
      * non-numeric entries in numeric columns           -> message containing the column and "non-numeric"
      * duplicated customer_id (when that column exists) -> message containing "duplicate"
      * (if require_target) missing target column / NaN target / target not in {"Yes","No"} -> message containing "target"
    Report ALL problems at once, not just the first.
    """
    # TODO (Milestone 1): implement - see the docstring above and Lesson 3 (validate_churn_frame).
    raise NotImplementedError("TODO (M1): implement validate_frame")


def assert_valid(df: pd.DataFrame, **kwargs) -> pd.DataFrame:
    problems = validate_frame(df, **kwargs)
    if problems:
        raise DataValidationError("Data validation failed:\n  - " + "\n  - ".join(problems))
    return df


def load_data(path) -> pd.DataFrame:
    """Read a CSV and refuse to continue if it is not valid training data."""
    return assert_valid(pd.read_csv(path))


def split_xy(df: pd.DataFrame):
    return df[RAW_FEATURES], (df[TARGET] == "Yes").astype(int)
