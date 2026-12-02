PY ?= python
export PYTHONPATH := src

.PHONY: install gate synthetic panel-wfp panel-kamis train test lint api monitor docker demo lock clean

install:            ## editable install with dev tools
	$(PY) -m pip install -e ".[dev]"

gate:               ## check every data source, download WFP, write data/data_gate_report.md
	$(PY) scripts/data_gate.py

synthetic:          ## SYNTHETIC data in the WFP layout (for testing the code only)
	$(PY) scripts/make_synthetic.py

panel-wfp:          ## real monthly data: make panel-wfp WFP_CSV=data/raw/wfp_hdx/<date>/wfp_food_prices_ken.csv
	$(PY) -m bei.data.build_panel --source wfp --input $(WFP_CSV)

panel-kamis:        ## weekly data: make panel-kamis KAMIS_CSV=data/raw/zindi/kamis_maize_prices.csv
	$(PY) -m bei.data.build_panel --source kamis --input $(KAMIS_CSV) --commodity maize --frequency W

train:              ## backtest, select champion, write models/champion
	$(PY) -m bei.training.train

test:
	$(PY) -m pytest -q

lint:
	$(PY) -m ruff check src tests scripts

api:                ## http://localhost:8000/docs
	$(PY) -m uvicorn bei.serving.api.main:create_app --factory --reload --port 8000

monitor:
	$(PY) -m bei.monitoring.report

docker:
	docker build -t bei:latest .

demo: synthetic      ## full pipeline on SYNTHETIC data, then serve it
	$(PY) -m bei.data.build_panel --source wfp --input data/raw/synthetic/wfp_synthetic.csv
	$(PY) -m bei.training.train
	$(MAKE) api

lock:               ## produce a fully pinned requirements.lock (needs pip-tools)
	$(PY) -m pip install pip-tools && pip-compile pyproject.toml -o requirements.lock

clean:
	rm -rf data/processed/* models/champion models/archive reports/* logs/*
