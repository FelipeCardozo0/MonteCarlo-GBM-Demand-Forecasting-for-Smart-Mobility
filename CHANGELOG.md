# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.1.0] - 2024-10-17

### Added
- Initial release of GBM demand forecasting pipeline
- Core modules: config, io, preprocess, features, baseline, gbm, backtest, metrics
- CLI interface with Typer for all pipeline commands
- Comprehensive test suite with pytest
- Docker containerization
- Makefile for workflow automation
- Complete documentation (README, operational memo, citation)
- Visualization suite (fan charts, heatmaps, diagnostic plots)
- Scenario analysis framework
- Walk-forward backtesting with rolling/expanding windows
- Variance reduction techniques (antithetic sampling)
- Regime-specific GBM parameters with shrinkage
- Pydantic-based type-safe configuration
- Pre-commit hooks for code quality
- Jupyter notebooks for EDA

### Features
- GLM/GAM baseline models with Fourier seasonality
- GBM calibration on multiplicative residuals
- Monte Carlo simulation (10,000+ paths)
- Probabilistic metrics (CRPS, pinball loss, coverage)
- Weather and calendar scenario stress tests
- Production-grade error handling and logging
- Reproducible results with fixed seeds

### Dependencies
- Python ≥3.10
- Key packages: numpy, pandas, scipy, statsmodels, scikit-learn, matplotlib
- Configuration: pydantic, pyyaml
- CLI: typer
- Testing: pytest, hypothesis

## [Unreleased]

### Planned
- Jump-diffusion model for residuals
- Hidden Markov regime switching
- FastAPI service endpoint
- Real-time streaming forecasts
- Multi-city model variants
- Automated model retraining pipeline

