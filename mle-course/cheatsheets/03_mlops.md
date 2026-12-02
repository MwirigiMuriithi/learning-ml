# Cheat sheet 3 — MLOps (Lesson 5)

## Reproducibility = code + data + environment + config + seed
`git SHA` · data hash · pinned requirements/Docker image · params logged with the run · explicit seeds everywhere.

## MLflow
```python
mlflow.set_tracking_uri("sqlite:///mlflow.db")
mlflow.set_experiment("churn")
with mlflow.start_run(run_name="rf-100"):
    mlflow.log_params({"model_type": "rf", "seed": 42})
    mlflow.log_metrics({"roc_auc": 0.83, "log_loss": 0.43})
    mlflow.set_tags({"git_sha": sha, "data_hash": h})
    mlflow.log_figure(fig, "roc.png")
    mlflow.sklearn.log_model(pipe, name="model", serialization_format="cloudpickle", input_example=X.head(3))
runs = mlflow.search_runs(experiment_names=["churn"], order_by=["metrics.log_loss ASC"])
mv = mlflow.register_model(f"runs:/{run_id}/model", "churn")
MlflowClient().set_registered_model_alias("churn", "champion", mv.version)    # promote / roll back = move alias
model = mlflow.sklearn.load_model("models:/churn@champion")
```
UI: `mlflow ui --backend-store-uri sqlite:///mlflow.db`.

## CI/CD/CT
| Layer | Check |
|---|---|
| code | unit tests, lint |
| data | validation on a sample |
| pipeline | smoke-train on a few hundred rows |
| model | metric ≥ bar, **not worse than champion**, behavioural tests |
| API | contract tests (`TestClient`) |
| container | Dockerfile lint, image builds, `/health` answers |

Rollouts: rolling · **blue/green** (instant rollback) · **canary** (1→10→50→100%) · **shadow** (log, don't return) · A/B (measure business impact). *Deploy ≠ release.*

## Monitoring layers
system (latency, 5xx) · data quality · **data drift (no labels needed — early warning)** · model performance (labels arrive late) · business KPIs.

| Drift type | Changes | Needs labels to confirm? |
|---|---|---|
| Covariate / data drift | P(X) | no |
| Label (prior) shift | P(y) | yes |
| Concept drift | P(y\|X) | yes |
| Model decay | performance | yes |

**PSI** = Σ (cur% − ref%) · ln(cur%/ref%) with reference-quantile bins: `<0.10` stable · `0.10–0.25` moderate · `>0.25` major.
Small samples inflate PSI → minimum window sizes. Prefer effect sizes (PSI, KS stat) to p-values for alerts. Alert on **sustained** breaches. Every alert needs an owner and a runbook.

**AUC can hide decay** — also track log-loss, calibration gap (mean(p) − mean(y)), and recall at your operating threshold.

Playbook on a drift alarm: ① is the data broken? ② is the change real? ③ evaluate champion vs retrained challenger on recent data ④ promote/roll back/escalate ⑤ document.
