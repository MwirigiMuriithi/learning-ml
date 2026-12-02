"""Dockerfile / .dockerignore linters used by test_packaging.py (same rules as Lesson 4)."""
import re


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
