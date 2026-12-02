"""Train, backtest, select a champion, and write a versioned artifact.

    python -m bei.training.train --panel data/processed/panel.parquet

Flow: rolling-origin backtest (selection period only) -> pre-declared champion rule -> ONE locked-period
evaluation -> final fit on all labelled data -> conformal half-widths from backtest residuals -> artifact.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
import shutil
import subprocess
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn

from bei.config import Config, load_config
from bei.evaluation.backtest import run_backtest, run_locked
from bei.evaluation.metrics import summarize
from bei.features.build import CAT_COLS, KEYS, build_supervised, feature_columns
from bei.models.intervals import conformal_halfwidth
from bei.models.ml import make_pipeline
from bei.timeutils import add_periods

COMPONENTS = {"ridge": ["ridge"], "hgb": ["hgb"], "ridge_hgb_avg": ["ridge", "hgb"],
              "naive": [], "seasonal_naive": []}


def select_champion(summary: pd.DataFrame, cfg: Config) -> tuple[str, str]:
    """Pre-declared rule: an ML candidate must beat the best baseline's rMAE by `min_improvement`
    at the main horizon; otherwise the best baseline ships (a legitimate outcome)."""
    h = cfg.fs.main_horizon if cfg.fs.main_horizon in summary["horizon"].unique() else int(summary["horizon"].min())
    s = summary[summary["horizon"] == h].set_index("model")["rmae"].dropna()
    baselines = [b for b in cfg.selection.baselines if b in s.index]
    best_base = min(baselines, key=lambda b: s[b])
    cands = s.drop(index=baselines, errors="ignore")
    if cands.empty:
        return best_base, f"no ML candidates; shipping {best_base}"
    best = cands.idxmin()
    need = s[best_base] * (1 - cfg.selection.min_improvement)
    if cands[best] <= need:
        return best, (f"{best} rMAE {cands[best]:.3f} beats best baseline {best_base} ({s[best_base]:.3f}) "
                      f"by >= {cfg.selection.min_improvement:.0%} at horizon {h}")
    return best_base, (f"no candidate beat {best_base} ({s[best_base]:.3f}) by {cfg.selection.min_improvement:.0%}; "
                       f"best was {best} ({cands[best]:.3f}). Shipping the baseline.")


def _git_sha() -> str:
    try:
        return subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True,
                              timeout=5).stdout.strip() or "unknown"
    except Exception:  # noqa: BLE001
        return "unknown"


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _next_version(models_dir: Path) -> str:
    prefix = datetime.now(timezone.utc).strftime("%Y.%m")
    existing = [p.name for p in (models_dir / "archive").glob(f"{prefix}.*")] if (models_dir / "archive").exists() else []
    cur = models_dir / "champion" / "metadata.json"
    if cur.exists():
        existing.append(json.loads(cur.read_text())["version"])
    nums = [int(v.split(".")[-1]) for v in existing if v.startswith(prefix)]
    return f"{prefix}.{(max(nums) + 1) if nums else 0}"


def _metric_dict(df: pd.DataFrame, model: str) -> dict:
    d = df[df["model"] == model]
    return {int(r.horizon): {"rmae": round(float(r.rmae), 4), "wape": round(float(r.wape), 4),
                             "mae": round(float(r.mae), 3), "n": int(r.n)} for r in d.itertuples()}


def run(panel_path: str, models_dir: str = "models", reports_dir: str = "reports", cfg: Config | None = None,
        model_name: str = "bei-global", use_mlflow: bool = False) -> Path:
    cfg = cfg or load_config()
    fs = cfg.fs
    panel = pd.read_parquet(panel_path)
    max_period = panel["period"].max()
    locked_cut = add_periods(max_period, -fs.locked_test_periods, cfg.frequency)
    reports, models_root = Path(reports_dir), Path(models_dir)
    reports.mkdir(parents=True, exist_ok=True)
    print(f"panel {panel['period'].min().date()} to {max_period.date()}; locked test after {locked_cut.date()}")

    sups, feats, sel_preds = {}, None, []
    for h in fs.horizons:
        sup = build_supervised(panel, h, cfg).dropna(subset=["y"]).reset_index(drop=True)
        sups[h] = sup
        feats = feats or feature_columns(sup)
        sel = sup[sup["target_period"] <= locked_cut].reset_index(drop=True)
        print(f"horizon {h}: {len(sel):,} selection rows -> backtest")
        sel_preds.append(run_backtest(sel, feats, cfg, h))
    preds = pd.concat(sel_preds, ignore_index=True)
    summary = summarize(preds)
    by_commodity = summarize(preds, by=["commodity"])
    champion, reason = select_champion(summary, cfg)
    print("champion:", champion, "|", reason)

    locked = pd.concat([run_locked(sups[h], feats, cfg, h, locked_cut) for h in fs.horizons], ignore_index=True)
    locked_summary = summarize(locked)

    # conformal half-widths per horizon from the champion's out-of-sample backtest residuals (log space)
    levels = cfg.selection.interval_levels
    champ_preds = preds[preds["model"] == champion]
    halfwidths = {}
    for h in fs.horizons:
        r = (champ_preds[champ_preds["horizon"] == h]["y_true"] - champ_preds[champ_preds["horizon"] == h]["y_pred"]).abs()
        halfwidths[h] = {f"{int(lv * 100)}": conformal_halfwidth(r.to_numpy(), 1 - lv) for lv in levels}

    # final fit on ALL labelled data (including the locked period) for the shipped model
    pipelines = {}
    for h in fs.horizons:
        pipelines[h] = {}
        for comp in COMPONENTS[champion]:
            pipe = make_pipeline(comp, feats, cfg)
            pipe.fit(sups[h][feats + CAT_COLS], sups[h]["y"])
            pipelines[h][comp] = pipe

    version = _next_version(models_root)
    out = models_root / "champion"
    if out.exists():
        old = json.loads((out / "metadata.json").read_text())["version"] if (out / "metadata.json").exists() else "old"
        (models_root / "archive").mkdir(parents=True, exist_ok=True)
        shutil.move(str(out), str(models_root / "archive" / old))
    out.mkdir(parents=True)
    joblib.dump({"kind": champion, "components": COMPONENTS[champion], "pipelines": pipelines,
                 "feature_cols": feats, "cat_cols": CAT_COLS}, out / "model.joblib", compress=3)
    history = panel[["period", *KEYS, "price"]].copy()
    history.to_parquet(out / "history.parquet", index=False)

    meta = {
        "model_name": model_name, "version": version, "kind": champion, "selection_reason": reason,
        "trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds"), "git_sha": _git_sha(),
        "data_hash": "sha256:" + _sha256(Path(panel_path)), "model_sha256": _sha256(out / "model.joblib"),
        "frequency": cfg.frequency, "horizons": fs.horizons, "main_horizon": fs.main_horizon,
        "season_period": fs.season_period,
        "train_window": {"start": str(panel["period"].min().date()), "end": str(max_period.date())},
        "locked_test_after": str(locked_cut.date()),
        "feature_columns": feats, "cat_columns": CAT_COLS, "interval_halfwidth_log": halfwidths,
        "config": cfg.model_dump(),
        "supported_series": [dict(zip(KEYS, k)) for k, _ in panel.groupby(KEYS)],
        "backtest": _metric_dict(summary, champion), "backtest_naive": _metric_dict(summary, "naive"),
        "locked_test": _metric_dict(locked_summary, champion),
        "libraries": {"python": platform.python_version(), "scikit-learn": sklearn.__version__,
                      "pandas": pd.__version__, "numpy": np.__version__},
    }
    (out / "metadata.json").write_text(json.dumps(meta, indent=2))

    preds.to_parquet(reports / "backtest_predictions.parquet", index=False)
    summary.to_csv(reports / "backtest_summary.csv", index=False)
    by_commodity.to_csv(reports / "backtest_by_commodity.csv", index=False)
    locked_summary.to_csv(reports / "locked_test_summary.csv", index=False)
    (reports / "champion.json").write_text(json.dumps({"champion": champion, "reason": reason, "version": version}, indent=2))

    if use_mlflow:
        _log_mlflow(meta, summary, locked_summary, reports, out)
    print(f"artifact written to {out} (version {version}); reports in {reports}/")
    return out


def _log_mlflow(meta, summary, locked_summary, reports: Path, out: Path) -> None:
    try:
        import mlflow
    except ImportError:
        print("mlflow not installed (pip install mlflow); skipping tracking")
        return
    mlflow.set_experiment("bei-backtests")
    with mlflow.start_run(run_name=f"{meta['kind']}_{meta['version']}"):
        mlflow.set_tags({"git_sha": meta["git_sha"], "data_hash": meta["data_hash"], "frequency": meta["frequency"]})
        mlflow.log_params({"champion": meta["kind"], "horizons": str(meta["horizons"]), "version": meta["version"]})
        for h, m in meta["backtest"].items():
            mlflow.log_metrics({f"backtest_rmae_h{h}": m["rmae"], f"backtest_wape_h{h}": m["wape"]})
        for h, m in meta["locked_test"].items():
            mlflow.log_metrics({f"locked_rmae_h{h}": m["rmae"]})
        mlflow.log_artifacts(str(reports), artifact_path="reports")
        mlflow.log_artifact(str(out / "metadata.json"))


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--panel", default="data/processed/panel.parquet")
    ap.add_argument("--models-dir", default="models")
    ap.add_argument("--reports-dir", default="reports")
    ap.add_argument("--frequency", choices=["M", "W"])
    ap.add_argument("--mlflow", action="store_true", help="log the run to MLflow (needs `pip install mlflow`)")
    a = ap.parse_args(argv)
    run(a.panel, a.models_dir, a.reports_dir, load_config(a.frequency), use_mlflow=a.mlflow)


if __name__ == "__main__":
    main()
