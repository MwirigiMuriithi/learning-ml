"""Training pipeline.   Usage:
    python -m churnguard.train --data data/telco_churn.csv --store artifacts --model logreg --seed 42
"""
import argparse
import json

from sklearn.metrics import accuracy_score, brier_score_loss, log_loss, roc_auc_score
from sklearn.model_selection import train_test_split

from .data import RAW_FEATURES, load_data, split_xy
from .pipeline import build_pipeline
from .store import ModelStore


class ModelQualityError(RuntimeError):
    """The trained model did not meet the minimum quality bar - it must NOT be registered."""


def evaluate(model, X, y) -> dict:
    p = model.predict_proba(X)[:, 1]
    return {
        "roc_auc": round(float(roc_auc_score(y, p)), 4),
        "log_loss": round(float(log_loss(y, p)), 4),
        "brier": round(float(brier_score_loss(y, p)), 4),
        "accuracy": round(float(accuracy_score(y, p >= 0.5)), 4),
    }


def log_run_to_mlflow(tracking_uri: str, experiment: str, params: dict, metrics: dict, pipeline, tags: dict) -> None:
    """Record ONE run in MLflow: the params, the metrics, the tags and the fitted pipeline as a model artifact."""
    # TODO (Milestone 5): `import mlflow` here (a lazy import keeps the API image small), then:
    #   set_tracking_uri -> set_experiment -> start_run -> log_params / log_metrics / set_tags -> mlflow.sklearn.log_model(pipeline, name="model", serialization_format="cloudpickle")
    raise NotImplementedError("TODO (M5): implement log_run_to_mlflow")


def train(data_path, store_root, name="churn", model="logreg", seed=42, test_size=0.2,
          min_auc=0.70, notes="", mlflow_tracking_uri=None, mlflow_experiment="churnguard") -> dict:
    """Run the full training pipeline and return {"name", "version", "metrics", "n_train"}.

    Steps (Lesson 3): load+VALIDATE -> stratified split (random_state=seed) -> build_pipeline(model, seed).fit ->
    evaluate on the held-out split -> QUALITY GATE (raise ModelQualityError if roc_auc < min_auc; save NOTHING) ->
    ModelStore(store_root).save(name, pipeline, metrics, features=RAW_FEATURES, notes=notes, training_data=X_train,
    extra={"model_type": model, "seed": seed, "test_size": test_size}) -> (Milestone 5) if mlflow_tracking_uri is set,
    also call log_run_to_mlflow(...) with params {model_type, seed, test_size}, the metrics, and tags {model_version, data_hash}.
    """
    # TODO (Milestone 1): implement the steps listed in the docstring (Milestone 5 adds the MLflow call).
    raise NotImplementedError("TODO (M1): implement train")


def main(argv=None):
    p = argparse.ArgumentParser(description="Train and register a churn model")
    p.add_argument("--data", required=True)
    p.add_argument("--store", required=True, help="model store root directory")
    p.add_argument("--name", default="churn")
    p.add_argument("--model", default="logreg", choices=["logreg", "rf", "gbm"])
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--min-auc", type=float, default=0.70)
    p.add_argument("--notes", default="")
    p.add_argument("--mlflow-uri", default=None, help="e.g. sqlite:///mlflow.db  (enables experiment tracking)")
    a = p.parse_args(argv)
    result = train(a.data, a.store, a.name, a.model, a.seed, min_auc=a.min_auc, notes=a.notes,
                   mlflow_tracking_uri=a.mlflow_uri)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
