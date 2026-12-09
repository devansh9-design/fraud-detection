PY ?= .venv/bin/python
ifeq ($(OS),Windows_NT)
PY = .venv/Scripts/python
endif

.PHONY: setup data eda train evaluate experiments docs api app test lint docker

setup:            ## create the venv and install everything
	uv venv --python 3.12 .venv && uv pip install --python .venv -r requirements-dev.txt

data:             ## download + verify the dataset into data/raw/
	$(PY) scripts/download_data.py

eda:              ## DuckDB SQL queries -> reports/eda.md
	$(PY) scripts/run_eda.py

train:            ## model comparison on validation, calibration, threshold, SHAP; then leakage demo
	$(PY) scripts/train.py --trials 50
	$(PY) scripts/leakage_experiment.py
	$(PY) scripts/export_experiments.py

evaluate:         ## the one-time test evaluation (refuses to run twice)
	$(PY) scripts/final_evaluation.py
	$(PY) scripts/make_demo_sample.py
	$(PY) scripts/export_experiments.py
	$(PY) scripts/build_docs.py

experiments:      ## refresh reports/experiments.md from MLflow
	$(PY) scripts/export_experiments.py

docs:             ## render README, model card, interview notes from logged artifacts
	$(PY) scripts/build_docs.py

api:              ## FastAPI on http://localhost:8000 (docs at /docs)
	$(PY) -m uvicorn api.main:app --reload --port 8000

app:              ## Streamlit demo on http://localhost:8501
	$(PY) -m streamlit run app/Score_a_transaction.py

test:
	$(PY) -m pytest -q

lint:
	$(PY) -m ruff check .

docker:
	docker build -t fraud-api . && docker run --rm -p 8000:8000 fraud-api
