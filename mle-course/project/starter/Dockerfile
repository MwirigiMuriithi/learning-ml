# ============================================================================
# MILESTONE 4 - write this Dockerfile.
#
# Goal: an image that serves the API on port 8000 using the model in ./artifacts.
# Build it AFTER training:   make train && docker build -t churnguard:1.0.0 .
#
# The tests in tests/test_packaging.py lint your file: pinned slim base image (match your
# Python minor version), WORKDIR, requirements.txt copied + installed BEFORE the code
# (--no-cache-dir), non-root USER, EXPOSE 8000, HEALTHCHECK on /health, exec-form CMD binding 0.0.0.0.
#
# Project-specific needs:
#   * `import churnguard` must work  ->  copy ./src and set PYTHONPATH (e.g. ENV PYTHONPATH=/app/src)
#   * copy ./artifacts into the image and set ENV CHURNGUARD_STORE_DIR to it
#   * start command:  uvicorn churnguard.api:app --host 0.0.0.0 --port 8000
#
# Stuck? Re-read Lesson 4 section 4 (line-by-line Dockerfile) - it is nearly the same file.
# ============================================================================
