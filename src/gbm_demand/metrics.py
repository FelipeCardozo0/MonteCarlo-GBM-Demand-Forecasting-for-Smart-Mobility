"""Probabilistic forecast evaluation metrics."""

import logging
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


def pinball_loss(y_true: np.ndarray, y_pred: np.ndarray, quantile: float) -> float:
    """Compute pinball loss (quantile loss).

    Args:
        y_true: True values.
        y_pred: Predicted quantile values.
        quantile: Quantile level (0 < quantile < 1).

    Returns:
        float: Mean pinball loss.
    """
    errors = y_true - y_pred
    loss = np.where(errors >= 0, quantile * errors, (quantile - 1) * errors)
    return np.mean(loss)


def coverage(
    y_true: np.ndarray,
    lower: np.ndarray,
    upper: np.ndarray,
) -> float:
    """Compute empirical coverage of prediction intervals.

    Args:
        y_true: True values.
        lower: Lower bound of prediction interval.
        upper: Upper bound of prediction interval.

    Returns:
        float: Empirical coverage (fraction of points inside interval).
    """
    inside = (y_true >= lower) & (y_true <= upper)
    return np.mean(inside)


def sharpness(lower: np.ndarray, upper: np.ndarray) -> float:
    """Compute sharpness (mean interval width).

    Args:
        lower: Lower bound of prediction interval.
        upper: Upper bound of prediction interval.

    Returns:
        float: Mean interval width.
    """
    return np.mean(upper - lower)


def crps_empirical(y_true: np.ndarray, forecast_samples: np.ndarray) -> float:
    """Compute empirical Continuous Ranked Probability Score.

    CRPS measures the integral of the squared difference between the forecast CDF
    and the empirical CDF of the observation.

    Args:
        y_true: True values of shape (n,).
        forecast_samples: Forecast samples of shape (n, n_samples) or (n_samples,) if single forecast.

    Returns:
        float: Mean CRPS.
    """
    if forecast_samples.ndim == 1:
        forecast_samples = forecast_samples.reshape(1, -1)
        y_true = np.array([y_true])

    n = len(y_true)
    crps_values = np.zeros(n)

    for i in range(n):
        samples = forecast_samples[i]
        y = y_true[i]

        # Sort samples
        samples_sorted = np.sort(samples)

        # Empirical CDF approach
        # CRPS = E[|X - y|] - 0.5 * E[|X - X'|]
        # where X, X' are independent samples from forecast distribution

        term1 = np.mean(np.abs(samples - y))
        term2 = 0.5 * np.mean(np.abs(samples[:, None] - samples[None, :]))

        crps_values[i] = term1 - term2

    return np.mean(crps_values)


def bias(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Compute mean error (bias).

    Args:
        y_true: True values.
        y_pred: Predicted values.

    Returns:
        float: Mean error.
    """
    return np.mean(y_pred - y_true)


def mae(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Compute mean absolute error.

    Args:
        y_true: True values.
        y_pred: Predicted values.

    Returns:
        float: Mean absolute error.
    """
    return np.mean(np.abs(y_true - y_pred))


def rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Compute root mean squared error.

    Args:
        y_true: True values.
        y_pred: Predicted values.

    Returns:
        float: Root mean squared error.
    """
    return np.sqrt(np.mean((y_true - y_pred) ** 2))


def evaluate_forecast(
    y_true: np.ndarray,
    forecast_paths: np.ndarray,
    quantile_levels: List[float] = [0.1, 0.5, 0.9],
    coverage_levels: List[float] = [0.8, 0.95],
) -> Dict[str, float]:
    """Comprehensive forecast evaluation.

    Args:
        y_true: True values of shape (horizon,).
        forecast_paths: Forecast paths of shape (n_paths, horizon).
        quantile_levels: Quantile levels for pinball loss.
        coverage_levels: Nominal coverage levels for intervals.

    Returns:
        Dict[str, float]: Dictionary of metric names and values.
    """
    metrics = {}

    # Compute quantiles
    quantiles_dict = {}
    for q in quantile_levels + [(1 - c) / 2 for c in coverage_levels] + [(1 + c) / 2 for c in coverage_levels]:
        quantiles_dict[q] = np.quantile(forecast_paths, q, axis=0)

    # Median prediction
    y_pred_median = quantiles_dict[0.5]

    # Point forecast metrics
    metrics["bias"] = bias(y_true, y_pred_median)
    metrics["mae"] = mae(y_true, y_pred_median)
    metrics["rmse"] = rmse(y_true, y_pred_median)

    # Pinball losses
    for q in quantile_levels:
        y_pred_q = quantiles_dict[q]
        metrics[f"pinball_{int(q*100)}"] = pinball_loss(y_true, y_pred_q, q)

    # Coverage and sharpness
    for c in coverage_levels:
        lower_q = (1 - c) / 2
        upper_q = (1 + c) / 2
        lower = quantiles_dict[lower_q]
        upper = quantiles_dict[upper_q]

        metrics[f"coverage_{int(c*100)}"] = coverage(y_true, lower, upper)
        metrics[f"sharpness_{int(c*100)}"] = sharpness(lower, upper)

    # CRPS
    metrics["crps"] = crps_empirical(y_true, forecast_paths.T)

    return metrics


def evaluate_by_horizon(
    y_true: np.ndarray,
    forecast_paths: np.ndarray,
    quantile_levels: List[float] = [0.1, 0.5, 0.9],
    coverage_levels: List[float] = [0.8, 0.95],
) -> pd.DataFrame:
    """Evaluate metrics at each forecast horizon.

    Args:
        y_true: True values of shape (horizon,).
        forecast_paths: Forecast paths of shape (n_paths, horizon).
        quantile_levels: Quantile levels.
        coverage_levels: Coverage levels.

    Returns:
        pd.DataFrame: Metrics by horizon.
    """
    horizon = len(y_true)
    results = []

    for h in range(horizon):
        metrics = evaluate_forecast(
            y_true[h : h + 1],
            forecast_paths[:, h : h + 1],
            quantile_levels,
            coverage_levels,
        )
        metrics["horizon"] = h + 1
        results.append(metrics)

    return pd.DataFrame(results)

