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
    if len(df) == 0:
        return ["dataframe is empty"]
    problems: list[str] = []

    missing_cols = [c for c in RAW_FEATURES if c not in df.columns]
    if missing_cols:
        problems.append(f"missing columns: {missing_cols}")

    for col in RAW_FEATURES:
        if col in df.columns and df[col].isna().mean() > max_missing_frac:
            problems.append(f"{col}: {df[col].isna().mean():.0%} missing (max allowed {max_missing_frac:.0%})")

    for col, allowed in ALLOWED_VALUES.items():
        if col in df.columns:
            unexpected = set(df[col].dropna().unique()) - allowed
            if unexpected:
                problems.append(f"{col}: unexpected values {sorted(map(str, unexpected))}")

    for col, (lo, hi) in NUMERIC_RANGES.items():
        if col in df.columns:
            as_num = pd.to_numeric(df[col], errors="coerce")
            non_numeric = int((df[col].notna() & as_num.isna()).sum())
            if non_numeric:
                problems.append(f"{col}: {non_numeric} non-numeric values")
            outside = int(((as_num < lo) | (as_num > hi)).sum())
            if outside:
                problems.append(f"{col}: {outside} values outside [{lo}, {hi}]")

    if "customer_id" in df.columns and df["customer_id"].duplicated().any():
        problems.append("customer_id: duplicate ids found")

    if require_target:
        if TARGET not in df.columns:
            problems.append(f"missing target column '{TARGET}'")
        else:
            if df[TARGET].isna().any():
                problems.append("target has missing values")
            bad = set(df[TARGET].dropna().unique()) - {"Yes", "No"}
            if bad:
                problems.append(f"target has unexpected values {sorted(map(str, bad))}")
    return problems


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
