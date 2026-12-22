# Developer shortcuts for post-stroke-plasticity-sim.
# Override the interpreter with e.g. `make setup PYTHON=python3.12`.

PYTHON ?= python3
VENV ?= .venv
BIN := $(VENV)/bin
NOTEBOOK := notebooks/01_experiments.ipynb

.PHONY: help setup test lint format notebook check clean

help:
	@echo "setup     Create $(VENV) and install runtime + dev dependencies"
	@echo "test      Run the test suite"
	@echo "lint      Run ruff lint and format checks"
	@echo "format    Auto-format and auto-fix with ruff"
	@echo "notebook  Execute $(NOTEBOOK) headlessly and save outputs in place"
	@echo "check     Run lint and tests"
	@echo "clean     Remove caches and build artefacts (keeps $(VENV))"

setup:
	$(PYTHON) -m venv $(VENV)
	$(BIN)/python -m pip install --upgrade pip
	$(BIN)/python -m pip install -r requirements-dev.txt

test:
	$(BIN)/python -m pytest

lint:
	$(BIN)/ruff check .
	$(BIN)/ruff format --check .

format:
	$(BIN)/ruff format .
	$(BIN)/ruff check --fix .

notebook:
	$(BIN)/jupyter nbconvert --to notebook --execute $(NOTEBOOK) \
		--inplace --ExecutePreprocessor.timeout=5400

check: lint test

clean:
	rm -rf .pytest_cache .ruff_cache .mypy_cache htmlcov .coverage
	find . -type d -name "__pycache__" -not -path "./$(VENV)/*" -prune -exec rm -rf {} +
