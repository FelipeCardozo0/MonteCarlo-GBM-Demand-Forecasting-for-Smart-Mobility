"""Test GBM model."""

import numpy as np
import pandas as pd
import pytest

from gbm_demand.gbm import GBMModel, calibrate_gbm, recompose, simulate_paths


def test_gbm_calibration():
    """Test GBM calibration."""
    # Generate synthetic residuals from GBM
    np.random.seed(42)
    n = 1000
    mu_true = 0.001
    sigma_true = 0.05
    dt = 1.0

    residuals = np.ones(n)
    for i in range(1, n):
        z = np.random.randn()
        residuals[i] = residuals[i-1] * np.exp((mu_true - 0.5 * sigma_true**2) * dt + sigma_true * np.sqrt(dt) * z)

    residuals_series = pd.Series(residuals)

    # Calibrate
    model = calibrate_gbm(residuals_series, by_hour=False)

    # Check parameters are close to true values (with tolerance)
    assert model.global_params is not None
    assert abs(model.global_params.mu - mu_true) < 0.01
    assert abs(model.global_params.sigma - sigma_true) < 0.01


def test_gbm_simulation():
    """Test GBM simulation."""
    model = GBMModel(by_hour=False)
    model.global_params = type('obj', (object,), {'mu': 0.001, 'sigma': 0.05})()

    R0 = 1.0
    horizon = 24
    n_paths = 1000
    seed = 42

    paths = simulate_paths(model, R0, horizon, n_paths, seed=seed, antithetic=False)

    # Check shape
    assert paths.shape == (n_paths, horizon + 1)

    # Check initial value
    assert np.all(paths[:, 0] == R0)

    # Check paths are positive
    assert np.all(paths > 0)


def test_antithetic_variance_reduction():
    """Test that antithetic sampling reduces variance."""
    model = GBMModel(by_hour=False)
    model.global_params = type('obj', (object,), {'mu': 0.0, 'sigma': 0.1})()

    R0 = 1.0
    horizon = 10
    n_paths = 1000
    seed = 42

    # Vanilla sampling
    paths_vanilla = simulate_paths(model, R0, horizon, n_paths, seed=seed, antithetic=False)
    var_vanilla = paths_vanilla[:, -1].var()

    # Antithetic sampling
    paths_antithetic = simulate_paths(model, R0, horizon, n_paths, seed=seed, antithetic=True)
    var_antithetic = paths_antithetic[:, -1].var()

    # Antithetic should have lower or similar variance
    # Note: This is a statistical test, may occasionally fail due to randomness
    assert var_antithetic <= var_vanilla * 1.1  # Allow 10% tolerance


def test_recompose():
    """Test demand recomposition."""
    baseline = np.array([100, 110, 120, 130])
    residual_paths = np.array([
        [1.0, 1.1, 1.2, 1.3],
        [1.0, 0.9, 0.8, 0.7],
    ])

    demand_paths = recompose(baseline, residual_paths)

    # Check shape
    assert demand_paths.shape == (2, 4)

    # Check values
    expected = np.array([
        [100, 121, 144, 169],
        [100, 99, 96, 91],
    ])
    np.testing.assert_array_almost_equal(demand_paths, expected, decimal=1)

    # Check positivity
    assert np.all(demand_paths >= 0)

