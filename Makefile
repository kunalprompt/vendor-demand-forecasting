INPUT ?= data/raw/sample.csv
OUTPUT ?= data/processed/forecasts.csv

.PHONY: install sample pipeline mlflow-ui test

install:
	pip install -r requirements.txt ruff pytest

sample:
	python -m ml_project.sample_data

pipeline:
	python -m ml_project.pipeline --input $(INPUT) --output $(OUTPUT)

mlflow-ui:
	mlflow ui --port 5001

test:
	ruff check src tests
	ruff format --check src tests
	pytest -q
