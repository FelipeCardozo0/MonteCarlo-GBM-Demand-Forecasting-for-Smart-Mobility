.PHONY: setup install data lint test build run all clean

PYTHON := python3
VENV := venv
BIN := $(VENV)/bin
PROJECT_ROOT := $(shell pwd)

setup:
	@echo "Creating virtual environment..."
	$(PYTHON) -m venv $(VENV)
	@echo "Virtual environment created at $(VENV)/"

install: setup
	@echo "Installing dependencies..."
	$(BIN)/pip install --upgrade pip setuptools wheel
	$(BIN)/pip install -r requirements.txt
	$(BIN)/pip install -e .
	@echo "Installing pre-commit hooks..."
	$(BIN)/pre-commit install

data:
	@echo "Downloading data from Kaggle..."
	$(BIN)/python -m gbm_demand.cli data.pull
	@echo "Preparing data..."
	$(BIN)/python -m gbm_demand.cli data.prepare

lint:
	@echo "Running linters..."
	$(BIN)/ruff src/ tests/
	$(BIN)/black --check src/ tests/
	$(BIN)/isort --check src/ tests/
	$(BIN)/mypy src/

format:
	@echo "Formatting code..."
	$(BIN)/black src/ tests/
	$(BIN)/isort src/ tests/

test:
	@echo "Running tests..."
	$(BIN)/pytest tests/ -v

build:
	@echo "Building Docker image..."
	docker build -t gbm-demand:latest .

run:
	@echo "Running full pipeline..."
	$(BIN)/python -m gbm_demand.cli baseline.fit
	$(BIN)/python -m gbm_demand.cli gbm.calibrate
	$(BIN)/python -m gbm_demand.cli forecast.run --horizon 168
	$(BIN)/python -m gbm_demand.cli forecast.run --horizon 720
	$(BIN)/python -m gbm_demand.cli backtest.run --hmax 168 --step 24
	$(BIN)/python -m gbm_demand.cli backtest.report

all: install data lint test run
	@echo "Pipeline complete! Check reports/ for outputs."

clean:
	@echo "Cleaning up..."
	rm -rf $(VENV)
	rm -rf build dist *.egg-info
	rm -rf .pytest_cache .mypy_cache .ruff_cache
	rm -rf reports/figures/* reports/memo/*
	find . -type d -name __pycache__ -exec rm -rf {} +
	find . -type f -name "*.pyc" -delete

