.PHONY: install train test run docker-build docker-run drift clean
PY ?= python
export PYTHONPATH := src

install:            ## install runtime + dev dependencies
	$(PY) -m pip install -r requirements-dev.txt

train:              ## train + register a model into ./artifacts
	$(PY) -m churnguard.train --data data/telco_churn.csv --store artifacts --model logreg --seed 42

test:               ## run ALL tests
	$(PY) -m pytest -q

test-%:             ## run one milestone, e.g.  make test-m1
	$(PY) -m pytest -q -m $*

run:                ## start the API locally with auto-reload (needs `make train` first)
	uvicorn churnguard.api:app --reload

docker-build:       ## build the image (needs `make train` first)
	docker build -t churnguard:1.0.0 .

docker-run:
	docker run --rm -p 8000:8000 churnguard:1.0.0

drift:              ## drift report: week 11 of the production stream vs the training data
	$(PY) scripts/drift_report.py --reference data/telco_churn.csv --current data/churn_production_stream.csv --week 11

clean:
	rm -rf artifacts mlruns mlflow.db .pytest_cache
