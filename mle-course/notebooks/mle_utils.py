"""
mle_utils.py - small helpers shared by every notebook in the course.

You do NOT need to read this file to take the course, but you are welcome to.
It contains:

  * check() / scoreboard()   a tiny auto-grader for the exercises
  * data loaders             load_churn(), load_stream(), load_houses()
  * ensure_baseline_model()  trains + saves a v1.0.0 model if you skipped Lesson 1
  * start_server()/stop_server()   run a FastAPI app in the background from a notebook
  * lint_dockerfile()        a mini "Dockerfile best practices" checker (Lesson 4)
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import socket
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import requests
import sklearn
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

HERE = Path(__file__).resolve().parent
DATA_DIR = HERE.parent / "data"
WORK_DIR = HERE / "workspace"          # every notebook writes its files here
WORK_DIR.mkdir(exist_ok=True)

# ---------------------------------------------------------------------------
# The churn problem: column definitions used all over the course
# ---------------------------------------------------------------------------
NUMERIC = ["senior_citizen", "tenure_months", "monthly_charges", "total_charges", "num_support_calls"]
CATEGORICAL = ["partner", "dependents", "contract", "internet_service", "payment_method", "paperless_billing"]
FEATURES = NUMERIC + CATEGORICAL
TARGET = "churn"


def load_churn() -> pd.DataFrame:
    return pd.read_csv(DATA_DIR / "telco_churn.csv")


def load_stream() -> pd.DataFrame:
    return pd.read_csv(DATA_DIR / "churn_production_stream.csv")


def load_houses() -> pd.DataFrame:
    return pd.read_csv(DATA_DIR / "house_prices.csv")


# ---------------------------------------------------------------------------
# A tiny auto-grader
# ---------------------------------------------------------------------------
_RESULTS: dict[str, bool] = {}


def check(name: str, test, hint: str | None = None) -> bool:
    """Run one check. `test` is a function (or a bool). Prints PASS/FAIL, never crashes."""
    err = None
    try:
        ok = bool(test() if callable(test) else test)
    except Exception as e:  # noqa: BLE001 - we WANT to catch everything here
        ok, err = False, f"{type(e).__name__}: {e}"
    _RESULTS[name] = ok
    print(f"{'✅ PASS' if ok else '❌ FAIL'}  {name}")
    if not ok:
        if err:
            print(f"         error: {err}")
        if hint:
            print(f"         hint : {hint}")
    return ok


def scoreboard() -> None:
    """Print how many checks have passed so far in this notebook session."""
    total, passed = len(_RESULTS), sum(_RESULTS.values())
    bar = "█" * passed + "░" * (total - passed)
    print(f"\nScoreboard: {passed}/{total} checks passed  {bar}")
    if passed == total and total:
        print("🎉 Everything passes - nicely done!")
    elif total:
        print("Keep going - open the hints (▶) under any exercise that is still red.")


# ---------------------------------------------------------------------------
# Baseline pipeline + model (used when you skip ahead)
# ---------------------------------------------------------------------------
def build_baseline_pipeline(model=None) -> Pipeline:
    """impute -> scale/one-hot -> logistic regression. One object, whole recipe."""
    num = Pipeline([("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler())])
    cat = Pipeline(
        [
            ("impute", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ]
    )
    pre = ColumnTransformer([("num", num, NUMERIC), ("cat", cat, CATEGORICAL)])
    return Pipeline([("prep", pre), ("model", model if model is not None else LogisticRegression(max_iter=1000))])


def split_churn(df: pd.DataFrame | None = None, seed: int = 42):
    df = load_churn() if df is None else df
    X, y = df[FEATURES], (df[TARGET] == "Yes").astype(int)
    return train_test_split(X, y, test_size=0.2, random_state=seed, stratify=y)


def lib_versions() -> dict:
    import pydantic  # local import keeps module import light

    return {
        "python": sys.version.split()[0],
        "scikit-learn": sklearn.__version__,
        "pandas": pd.__version__,
        "numpy": np.__version__,
        "joblib": joblib.__version__,
        "pydantic": pydantic.__version__,
    }


def sha256_of(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def ensure_baseline_model(version: str = "v1.0.0", name: str = "churn") -> Path:
    """Make sure workspace/models/<name>/<version>/ exists. Returns the model.joblib path.

    Lesson 1 teaches you to build this yourself - this is the safety net for people
    who jump straight to Lesson 2.
    """
    folder = WORK_DIR / "models" / name / version
    model_path = folder / "model.joblib"
    if model_path.exists():
        return model_path
    folder.mkdir(parents=True, exist_ok=True)
    X_train, X_test, y_train, y_test = split_churn()
    pipe = build_baseline_pipeline().fit(X_train, y_train)
    auc = float(roc_auc_score(y_test, pipe.predict_proba(X_test)[:, 1]))
    joblib.dump(pipe, model_path)
    meta = {
        "name": name,
        "version": version,
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "metrics": {"roc_auc": round(auc, 4)},
        "features": FEATURES,
        "sha256": sha256_of(model_path),
        "library_versions": lib_versions(),
    }
    (folder / "metadata.json").write_text(json.dumps(meta, indent=2))
    return model_path


# ---------------------------------------------------------------------------
# Running a FastAPI app in the background (so a notebook can act as the "client")
# ---------------------------------------------------------------------------
def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def start_server(app: str, cwd: str | Path, env: dict | None = None, timeout: float = 30.0,
                 health_path: str = "/health"):
    """Start `uvicorn <app>` as a background process and wait until it answers.

    Returns (process, base_url). Always call stop_server(process) when you are done.
    """
    port = free_port()
    log = open(Path(cwd) / "server.log", "w")
    proc = subprocess.Popen(
        [sys.executable, "-m", "uvicorn", app, "--host", "127.0.0.1", "--port", str(port)],
        cwd=str(cwd),
        env={**os.environ, **(env or {})},
        stdout=log,
        stderr=subprocess.STDOUT,
    )
    base = f"http://127.0.0.1:{port}"
    deadline = time.time() + timeout
    while time.time() < deadline:
        if proc.poll() is not None:
            log.flush()
            raise RuntimeError(
                "Server exited early. Log:\n" + (Path(cwd) / "server.log").read_text()[-2000:]
            )
        try:
            requests.get(base + health_path, timeout=0.5)
            return proc, base
        except requests.RequestException:
            time.sleep(0.25)
    proc.terminate()
    raise TimeoutError("Server did not start in time. See server.log")


def stop_server(proc) -> None:
    if proc and proc.poll() is None:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()


# ---------------------------------------------------------------------------
# Lesson 4 - Dockerfile / .dockerignore linters (no Docker needed!)
# ---------------------------------------------------------------------------
def _instructions(text: str) -> list[tuple[str, str]]:
    """Split a Dockerfile into (INSTRUCTION, rest-of-line) pairs, joining '\\' continuations."""
    joined = re.sub(r"\\\s*\n", " ", text)
    out = []
    for line in joined.splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split(None, 1)
        out.append((parts[0].upper(), parts[1] if len(parts) > 1 else ""))
    return out


def lint_dockerfile(text: str) -> list[tuple[str, bool]]:
    """Return [(rule description, passed?)]. A 'good' ML-service Dockerfile passes all."""
    ins = _instructions(text)
    names = [i for i, _ in ins]
    rules: list[tuple[str, bool]] = []

    froms = [a for i, a in ins if i == "FROM"]
    base = froms[0].split()[0] if froms else ""
    pinned = bool(froms) and ":" in base and not base.endswith(":latest")
    rules.append(("Base image is pinned to a specific tag (not ':latest')", pinned))

    rules.append(("Sets a WORKDIR", "WORKDIR" in names))

    def first_idx(pred):
        return next((k for k, (i, a) in enumerate(ins) if pred(i, a)), None)

    req_copy = first_idx(lambda i, a: i == "COPY" and "requirements" in a)
    pip_inst = first_idx(lambda i, a: i == "RUN" and "pip install" in a)
    src_copy = first_idx(
        lambda i, a: i == "COPY" and "requirements" not in a and not a.startswith("--from")
    )
    cache_ok = (
        req_copy is not None and pip_inst is not None and src_copy is not None
        and req_copy < pip_inst < src_copy
    )
    rules.append(("Copies requirements.txt and installs BEFORE copying source code (layer caching)", cache_ok))

    pip_lines = [a for i, a in ins if i == "RUN" and "pip install" in a]
    rules.append(("pip install uses --no-cache-dir", bool(pip_lines) and all("--no-cache-dir" in a for a in pip_lines)))

    users = [a.strip() for i, a in ins if i == "USER"]
    rules.append(("Runs as a non-root USER", bool(users) and users[-1].lower() not in ("root", "0")))

    cmds = [a for i, a in ins if i in ("CMD", "ENTRYPOINT")]
    rules.append(("CMD/ENTRYPOINT uses exec form (JSON array)", bool(cmds) and cmds[-1].strip().startswith("[")))
    rules.append(("Server binds to 0.0.0.0 (otherwise unreachable from outside the container)",
                  bool(cmds) and "0.0.0.0" in cmds[-1]))

    secret_re = re.compile(r"(PASSWORD|SECRET|API_KEY|TOKEN)\s*=\s*\S+", re.I)
    leaks = [a for i, a in ins if i in ("ENV", "ARG") and secret_re.search(a)]
    rules.append(("No secrets baked into the image (ENV/ARG)", not leaks))

    rules.append(("Documents the port with EXPOSE", "EXPOSE" in names))
    rules.append(("Has a HEALTHCHECK", "HEALTHCHECK" in names))
    return rules


def lint_dockerignore(text: str) -> list[tuple[str, bool]]:
    lines = {l.strip().rstrip("/") for l in text.splitlines() if l.strip() and not l.startswith("#")}

    def has(*opts):
        return any(o in lines for o in opts)

    return [
        ("Ignores .git", has(".git")),
        ("Ignores __pycache__ / *.pyc", has("__pycache__", "**/__pycache__", "*.pyc", "*.py[cod]")),
        ("Ignores virtual environments (.venv / venv)", has(".venv", "venv", "env")),
        ("Ignores .env files (secrets!)", has(".env", "*.env", ".env*")),
        ("Ignores notebooks checkpoints / mlruns / big local artifacts",
         has(".ipynb_checkpoints", "mlruns", "mlflow.db", "*.ipynb")),
    ]


def report_rules(rules: list[tuple[str, bool]]) -> bool:
    for desc, ok in rules:
        print(("✅" if ok else "❌"), desc)
    ok = all(o for _, o in rules)
    print("\nAll rules pass 🎉" if ok else "\nSome rules still fail - keep editing.")
    return ok


# ---------------------------------------------------------------------------
# Lesson 3 - a tiny cron matcher (so you can TEST your cron expressions)
# ---------------------------------------------------------------------------
def cron_matches(expr: str, when: datetime) -> bool:
    """Does the 5-field cron expression `expr` fire at the moment `when`?

    Fields: minute hour day-of-month month day-of-week   (day-of-week: 0 = Sunday ... 6 = Saturday)
    Supported syntax: `*`, `*/n`, `a`, `a-b`, `a-b/n`, and comma lists.
    (Simplification: real cron ORs day-of-month and day-of-week when both are restricted; we AND them.)
    """
    fields = expr.split()
    if len(fields) != 5:
        raise ValueError("a cron expression needs exactly 5 fields")
    values = [when.minute, when.hour, when.day, when.month, (when.weekday() + 1) % 7]
    bounds = [(0, 59), (0, 23), (1, 31), (1, 12), (0, 6)]

    def field_ok(field: str, value: int, lo: int, hi: int) -> bool:
        for part in field.split(","):
            step = 1
            if "/" in part:
                part, step_s = part.split("/")
                step = int(step_s)
            if part == "*":
                start, end = lo, hi
            elif "-" in part:
                a, b = part.split("-")
                start, end = int(a), int(b)
            else:
                start = end = int(part)
            if start <= value <= end and (value - start) % step == 0:
                return True
        return False

    return all(field_ok(f, v, lo, hi) for f, v, (lo, hi) in zip(fields, values, bounds))


# Public alias used in Lesson 4's layer-cache simulator
dockerfile_instructions = _instructions
