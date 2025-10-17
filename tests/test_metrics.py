"""Test metrics."""

import numpy as np
import pytest

from gbm_demand.metrics import (
    bias,
    coverage,
    crps_empirical,
    mae,
    pinball_loss,
    rmse,
    sharpness,
)


def test_pinball_loss():
    """Test pinball loss calculation."""
    y_true = np.array([1.0, 2.0, 3.0, 4.0])
    y_pred = np.array([1.1, 1.9, 3.1, 3.9])

    # Median (tau=0.5)
    loss_50 = pinball_loss(y_true, y_pred, 0.5)
    assert loss_50 >= 0

    # Check known case
    y_true_simple = np.array([1.0])
    y_pred_simple = np.array([0.5])
    loss_simple = pinball_loss(y_true_simple, y_pred_simple, 0.5)
    assert loss_simple == 0.25  # 0.5 * (1.0 - 0.5)


def test_coverage():
    """Test coverage calculation."""
    y_true = np.array([1.0, 2.0, 3.0, 4.0])
    lower = np.array([0.5, 1.5, 2.5, 3.5])
    upper = np.array([1.5, 2.5, 3.5, 4.5])

    cov = coverage(y_true, lower, upper)
    assert cov == 1.0  # All points inside

    # Some outside
    lower_narrow = np.array([1.1, 2.1, 3.1, 4.1])
    upper_narrow = np.array([1.2, 2.2, 3.2, 4.2])
    cov_narrow = coverage(y_true, lower_narrow, upper_narrow)
    assert cov_narrow == 0.0  # All points outside


def test_sharpness():
    """Test sharpness calculation."""
    lower = np.array([0.0, 1.0, 2.0])
    upper = np.array([1.0, 2.0, 3.0])

    sharp = sharpness(lower, upper)
    assert sharp == 1.0


def test_crps_empirical():
    """Test CRPS calculation."""
    # Perfect forecast (point mass at true value)
    y_true = np.array([2.0])
    forecast_samples = np.array([[2.0, 2.0, 2.0, 2.0]])

    crps = crps_empirical(y_true, forecast_samples)
    assert crps < 0.01  # Should be close to zero

    # Spread out forecast
    forecast_spread = np.array([[1.0, 2.0, 3.0, 4.0]])
    crps_spread = crps_empirical(y_true, forecast_spread)
    assert crps_spread > crps


def test_bias():
    """Test bias calculation."""
    y_true = np.array([1.0, 2.0, 3.0])
    y_pred = np.array([1.5, 2.5, 3.5])

    b = bias(y_true, y_pred)
    assert b == 0.5  # Consistently over-predicting


def test_mae():
    """Test MAE calculation."""
    y_true = np.array([1.0, 2.0, 3.0])
    y_pred = np.array([1.5, 1.5, 3.5])

    m = mae(y_true, y_pred)
    assert m == 0.5


def test_rmse():
    """Test RMSE calculation."""
    y_true = np.array([1.0, 2.0, 3.0])
    y_pred = np.array([1.0, 2.0, 3.0])

    r = rmse(y_true, y_pred)
    assert r == 0.0

    # Non-zero case
    y_pred_off = np.array([2.0, 3.0, 4.0])
    r_off = rmse(y_true, y_pred_off)
    assert r_off == 1.0

