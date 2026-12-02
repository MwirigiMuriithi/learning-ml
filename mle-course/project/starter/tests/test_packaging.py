"""Milestones 3 & 4: CI workflow, Dockerfile, .dockerignore, docker-compose (no Docker needed to run these)."""
import ast
from pathlib import Path

import pytest
import yaml

from docker_lint import lint_dockerfile, lint_dockerignore

ROOT = Path(__file__).resolve().parents[1]


def read(rel: str) -> str:
    p = ROOT / rel
    return p.read_text() if p.exists() else ""


DOCKERFILE = read("Dockerfile")
DOCKERIGNORE = read(".dockerignore")


# ------------------------------------------------------------------ Milestone 4
@pytest.mark.m4
@pytest.mark.parametrize("rule,passed", lint_dockerfile(DOCKERFILE), ids=[r for r, _ in lint_dockerfile(DOCKERFILE)])
def test_dockerfile_follows_best_practices(rule, passed):
    assert passed, f"Dockerfile rule failed: {rule}"


@pytest.mark.m4
def test_dockerfile_runs_the_right_app_and_copies_what_it_needs():
    assert "churnguard.api:app" in DOCKERFILE
    assert "COPY src" in DOCKERFILE and "COPY artifacts" in DOCKERFILE
    assert "PYTHONPATH" in DOCKERFILE                                   # so `import churnguard` works inside the image
    assert "8000" in DOCKERFILE


@pytest.mark.m4
@pytest.mark.parametrize("rule,passed", lint_dockerignore(DOCKERIGNORE), ids=[r for r, _ in lint_dockerignore(DOCKERIGNORE)])
def test_dockerignore_rules(rule, passed):
    assert passed, f".dockerignore rule failed: {rule}"


@pytest.mark.m4
def test_dockerignore_does_not_exclude_what_the_image_needs():
    lines = {l.strip().rstrip("/") for l in DOCKERIGNORE.splitlines()}
    assert not ({"src", "artifacts", "requirements.txt"} & lines)


@pytest.mark.m4
def test_compose_file():
    cfg = yaml.safe_load(read("docker-compose.yml")) or {}
    api = (cfg.get("services") or {}).get("api") or {}
    env = api.get("environment") or {}
    env_map = env if isinstance(env, dict) else dict(i.split("=", 1) for i in env)
    assert api, "docker-compose.yml needs a service named 'api'"
    assert api.get("build") is not None
    assert "8000:8000" in [str(p) for p in api.get("ports", [])]
    assert any(k.startswith("CHURNGUARD_") for k in env_map), "configure the service via CHURNGUARD_* environment variables"
    assert "test" in (api.get("healthcheck") or {})
    assert api.get("restart") in ("unless-stopped", "always", "on-failure")


# ------------------------------------------------------------------ Milestone 3
@pytest.mark.m3
def test_ci_workflow():
    cfg = yaml.safe_load(read(".github/workflows/ci.yml")) or {}
    triggers = cfg.get("on", cfg.get(True))                              # YAML 1.1 parses `on:` as the boolean True
    names = set(triggers) if isinstance(triggers, (dict, list)) else {triggers}
    assert {"push", "pull_request"} <= names
    steps = [s for job in (cfg.get("jobs") or {}).values() for s in (job.get("steps") or [])]
    uses = [s.get("uses", "") for s in steps]
    runs = " ".join(s.get("run", "") for s in steps)
    assert any(u.startswith("actions/checkout") for u in uses)
    assert any(u.startswith("actions/setup-python") for u in uses)
    assert "pip install" in runs and "pytest" in runs
    assert "docker build" in runs, "CI should also prove the image builds"


@pytest.mark.m3
def test_you_wrote_at_least_three_tests_of_your_own():
    tree = ast.parse(read("tests/test_extra.py") or "")
    tests = [n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name.startswith("test_")]
    assert len(tests) >= 3, f"tests/test_extra.py has {len(tests)} test function(s); write at least 3"
    for t in tests:
        assert any(isinstance(n, ast.Assert) for n in ast.walk(t)), f"{t.name} has no assert - a test must check something"
